import copy

import pytest
import torch

from tests.test_multinode_predictor import predictor_case


def test_empirical_deadline_probability_is_monotone_and_reject_is_not_service():
    from wmsched_llm.multinode.latency_risk import LatencyRisk
    risk = LatencyRisk({(0, 0): torch.tensor([-1., 0., 2.]),
                        (0, 1): torch.tensor([-1., 0., 2.])}, reject_index=2)
    f = dict(latency_s=torch.tensor([10., 10., .1]), quality_prob=torch.tensor([.9, .9, 0.]),
             constraint_prob=torch.tensor([.1, .1, 1.]))
    low = risk.apply(f, 'gsm8k', 9.)
    middle = risk.apply(f, 'gsm8k', 10.)
    high = risk.apply(f, 'gsm8k', 12.)
    assert low['deadline_probability'][0] == pytest.approx(1/3)
    assert middle['deadline_probability'][0] == pytest.approx(2/3)
    assert high['deadline_probability'][0] == 1.
    assert middle['deadline_probability'][2] == 1.
    assert 'deadline_probability' not in f
    assert torch.equal(middle['latency_s'], f['latency_s'])


def test_current_risk_changes_decision_without_replacing_latency_or_quality():
    from wmsched_llm.multinode.planning import beam_values
    f = dict(latency_s=torch.tensor([1., 1.2]), quality_prob=torch.tensor([.95, .9]),
             deadline_probability=torch.tensor([.2, .95]))
    args = (torch.ones(2, dtype=torch.bool), [0., 0.], [0, 1], [1., 1.2], 2., [])
    risk = beam_values(f, *args, elapsed_s=0.)
    plain = beam_values({k: v for k, v in f.items() if k != 'deadline_probability'}, *args, elapsed_s=0.)
    assert int(plain.argmax()) == 0 and int(risk.argmax()) == 1
    assert risk.tolist() == pytest.approx([.95*.2+.5*.95-.1*.5, .9*.95+.5*.9-.1*.6])


def test_risk_quality_guard_preserves_expected_joint_not_point_feasibility():
    from wmsched_llm.multinode.planning import quality_safe_mask
    f = dict(latency_s=torch.tensor([1., 1.2]), quality_prob=torch.tensor([.95, .9]),
             deadline_probability=torch.tensor([.2, .95]))
    assert quality_safe_mask(f, torch.ones(2, dtype=torch.bool), 2.).tolist() == [False, True]


def test_fitting_ignores_validation_and_preserves_weights_and_online_state(predictor_case):
    from wmsched_llm.multinode.latency_risk import fit_latency_risk
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    data, _, _, path = predictor_case
    bundle = FrozenNodePredictor(data, 'fixture-data', path)
    before = {k: v.clone() for k, v in bundle.model.state_dict().items()}
    first = fit_latency_risk(data, bundle)
    changed = copy.deepcopy(data)
    changed['batches']['validation']['latency'] *= 100
    changed['episodes']['validation'][0]['quality'].zero_()
    second = fit_latency_risk(changed, bundle)
    assert first.state() == second.state()
    assert all(torch.equal(v, bundle.model.state_dict()[k]) for k, v in before.items())
    assert bundle.pending is None and not bundle.h.any() and not bundle.z.any()


@pytest.mark.parametrize('probabilities', [torch.tensor([float('nan'), .5]), torch.tensor([1.2, .5])])
def test_invalid_current_probability_is_rejected(probabilities):
    from wmsched_llm.multinode.planning import beam_values
    f = dict(latency_s=torch.ones(2), quality_prob=torch.ones(2), deadline_probability=probabilities)
    with pytest.raises(ValueError, match='probability|forecast'):
        beam_values(f, torch.ones(2, dtype=torch.bool), [0., 0.], [0, 1], [1., 1.], 2., [], elapsed_s=0.)
