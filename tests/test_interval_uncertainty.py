import copy

import pytest
import torch


def event(dt=1.):
    return dict(interval_s=dt, deadline_s=2., service_s=[1.5, 10.], quality=[1., 1.],
                allowed=[True, True], available=[True, True], rtt_s=[0., 0.])


def test_training_interval_laws_are_finite_mean_preserving_and_ignore_masked_targets():
    from wmsched_llm.multinode.interval_uncertainty import fit_interval_laws
    pred = torch.zeros(6, 2, 10)
    pred[..., 0] = torch.log1p(torch.tensor(5.))
    y = pred.clone()
    y[:, :, 0] = torch.log1p(torch.tensor([0., 0., 1., 5., 10., 20.]))[:, None]
    valid = torch.ones(6, 2, dtype=torch.bool)
    valid[-1, 1] = False
    laws = fit_interval_laws(pred, y, valid)
    y[-1, 1] = float('nan')
    assert fit_interval_laws(pred, y, valid) == laws
    for law in laws:
        assert len(law) == 2
        assert sum(a['probability'] for a in law) == pytest.approx(1.)
        assert sum(a['probability']*a['factor'] for a in law) == pytest.approx(1.)
        assert all(a['factor'] >= 0 for a in law)


def test_unobserved_horizon_is_explicitly_a_delta_fallback():
    from wmsched_llm.multinode.interval_uncertainty import fit_interval_laws
    p = torch.ones(2, 2, 10)
    y = p.clone()
    valid = torch.tensor([[True, False], [True, False]])
    y[:, 1] = float('nan')
    assert fit_interval_laws(p, y, valid)[1] == [dict(probability=1., factor=1.)]


def test_fitting_interval_laws_preserves_frozen_weights_and_input_tensors():
    from wmsched_llm.multinode.load_model import ArrivalModel
    from wmsched_llm.multinode.multistep import fit_training_interval_laws
    model = ArrivalModel(history=3, hidden=8, latent=3).eval().requires_grad_(False)
    training = dict(history=torch.rand(4, 3, 10), history_mask=torch.ones(4, 3, dtype=torch.bool),
                    targets=torch.rand(4, 2, 10), target_mask=torch.ones(4, 2, dtype=torch.bool))
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    inputs = {k: v.clone() for k, v in training.items()}
    fit_training_interval_laws(model, training, dict(batch_size=2, horizon=3), 'cpu')
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in weights.items())
    assert all(torch.equal(v, training[k]) for k, v in inputs.items())


def test_delta_uncertainty_exactly_reproduces_point_authorization_tree():
    from wmsched_llm.multinode.interval_uncertainty import interval_values
    from wmsched_llm.multinode.planning import nonanticipating_values
    f = dict(latency_s=torch.tensor([1., 1.1]), quality_prob=torch.tensor([.9, .9]))
    future = [event(.1), event(5.)]
    prior = [dict(probability=.75, allowed=[True, True]), dict(probability=.25, allowed=[True, False])]
    args = (f, torch.ones(2, dtype=torch.bool), [0., 0.], [0, 1], [1., 1.1], 2., future, prior)
    old = nonanticipating_values(*args, elapsed_s=.5, decision_cost_s=.04)
    new = interval_values(*args, [[dict(probability=1., factor=1.)]]*2,
                          elapsed_s=.5, decision_cost_s=.04)
    assert new.tolist() == pytest.approx(old.tolist(), abs=1e-6)


def test_interval_distribution_is_not_replaced_by_its_mean():
    from wmsched_llm.multinode.interval_uncertainty import interval_values
    from wmsched_llm.multinode.planning import nonanticipating_values
    f = dict(latency_s=torch.tensor([1., 1.1]), quality_prob=torch.tensor([.9, .9]))
    prior = [dict(probability=1., allowed=[True, False])]
    future = [event(2.)]
    args = (f, torch.ones(2, dtype=torch.bool), [0., 0.], [0, 1], [1., 1.1], 2., future, prior)
    law = [[dict(probability=.5, factor=0.), dict(probability=.5, factor=2.)]]
    scores = interval_values(*args, law, elapsed_s=0.)
    expected = sum(.5*nonanticipating_values(*args[:6], [event(dt)], prior, elapsed_s=0.) for dt in (0., 4.))
    assert scores.tolist() == pytest.approx(expected.tolist())
    assert not torch.allclose(scores, nonanticipating_values(*args, elapsed_s=0.))


def test_future_interval_is_not_revealed_to_an_earlier_action():
    from wmsched_llm.multinode.interval_uncertainty import interval_values
    from wmsched_llm.multinode.planning import nonanticipating_values
    f = dict(latency_s=torch.zeros(2), quality_prob=torch.tensor([.8, 1.]))
    future = [dict(interval_s=dt, deadline_s=1., service_s=[3., 1.], quality=[1., 1.],
                   allowed=[True, True], available=[True, True], rtt_s=[0., 0.]) for dt in (.5, .5, 10.)]
    prior = [dict(allowed=[True, True], probability=.5), dict(allowed=[True, False], probability=.5)]
    args = (f, torch.ones(2, dtype=torch.bool), [0., 0.], [0, 1], [1., 1.], 10.)
    laws = [[dict(factor=1., probability=1.)],
            [dict(factor=0., probability=.5), dict(factor=2., probability=.5)],
            [dict(factor=1., probability=1.)]]
    result = interval_values(*args, future, prior, laws, elapsed_s=0.)
    # Perfect future knowledge is an upper bound, not an implementable policy.
    clairvoyant = torch.zeros_like(result)
    for dt in (0., 1.):
        known = copy.deepcopy(future)
        known[1]['interval_s'] = dt
        clairvoyant += .5*nonanticipating_values(*args, known, prior, elapsed_s=0.)
    assert (result <= clairvoyant+1e-6).all()
    assert (result < clairvoyant-1e-6).any()


@pytest.mark.parametrize('law', [[], [dict(factor=-1., probability=1.)],
    [dict(factor=1., probability=.5)], [dict(factor=float('nan'), probability=1.)]])
def test_invalid_interval_laws_fail_closed(law):
    from wmsched_llm.multinode.interval_uncertainty import interval_values
    f = dict(latency_s=torch.ones(2), quality_prob=torch.ones(2))
    with pytest.raises(ValueError, match='interval|distribution'):
        interval_values(f, torch.ones(2, dtype=torch.bool), [0., 0.], [0, 1], [1., 1.], 2.,
                        [event()], [dict(allowed=[True, False], probability=1.)], [law], elapsed_s=0.)
