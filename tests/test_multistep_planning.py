import copy

import pytest
import torch

from tests.test_multinode_residual import prepared


def test_future_congestion_changes_first_action_and_branches_are_isolated():
    from wmsched_llm.multinode.planning import beam_values, advance_work
    forecast = dict(latency_s=torch.tensor([1., 1.1]), quality_prob=torch.tensor([.9, .9]))
    mask = torch.ones(2, dtype=torch.bool)
    work = [0., 0.]
    future = [dict(interval_s=.1, deadline_s=2., service_s=[1.5, 10.], quality=[1., 1.],
                   allowed=[True, True], rtt_s=[0., 0.])]
    one = beam_values(forecast, mask, work, [0, 1], [1., 1.1], 2., [], elapsed_s=0.)
    many = beam_values(forecast, mask, work, [0, 1], [1., 1.1], 2., future, elapsed_s=0.)
    assert int(one.argmax()) == 0 and int(many.argmax()) == 1
    assert work == [0., 0.]
    assert advance_work([2., 3.], .5, 0, 1.) == [2.5, 2.5]


def test_masked_current_action_and_untrusted_future_are_never_chosen():
    from wmsched_llm.multinode.planning import beam_values
    f = dict(latency_s=torch.tensor([1., .01]), quality_prob=torch.tensor([.6, 1.]))
    values = beam_values(f, torch.tensor([True, False]), [0., 0.], [0, 1], [1., .1], 2.,
                        [dict(interval_s=.1, deadline_s=1., service_s=[1., .1], quality=[1., 1.],
                              allowed=[True, False], rtt_s=[0., 0.])], elapsed_s=0.)
    assert int(values.argmax()) == 0 and values[1] == -torch.inf


def test_current_plan_ignores_future_actual_requests_and_preserves_factual_environment():
    from wmsched_llm.multinode.planning import plan_dispatch
    from wmsched_llm.multinode.session import MultiNodeSession
    from wmsched_llm.multinode.routing import analytic_forecast
    data = prepared()
    ep = data['episodes']['validation'][0]
    changed = copy.deepcopy(ep)
    changed['context'][1:, 7:9] *= 20
    changed['quality'].zero_()
    changed['inference_s'] *= 50
    changed['stage2_probabilities'] = changed['stage2_probabilities'].roll(1, -1)
    descriptor = torch.tensor([[.1, 0., .1, .1, 1.8, .2, .2, .2, .2, .2]])
    outputs = []
    for episode in (ep, changed):
        s = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        s.begin_decision(enable_probe=False)
        before = s.state().clone()
        outputs.append(plan_dispatch(s, data, analytic_forecast(s, data), descriptor))
        assert torch.equal(s.state(), before)
        assert s.env.cursor == 0 and not s.env.records and not s.env.probed
    assert torch.equal(outputs[0]['values'], outputs[1]['values'])
    assert outputs[0]['action'] == outputs[1]['action']


def test_plan_rejects_nonfinite_forecast():
    from wmsched_llm.multinode.planning import beam_values
    with pytest.raises(ValueError, match='finite|forecast'):
        beam_values(dict(latency_s=torch.tensor([float('nan')]), quality_prob=torch.ones(1)),
                    torch.ones(1, dtype=torch.bool), [0.], [0], [1.], 2., [], elapsed_s=0.)


def test_future_authorization_prior_is_training_only_and_enumerates_probabilities():
    from wmsched_llm.multinode.planning import fit_authorization_prior, authorization_scenarios
    data = prepared()
    prior = fit_authorization_prior(data)
    changed = copy.deepcopy(data)
    changed['episodes']['validation'][0]['allowed_nodes'] = [[]]*len(changed['episodes']['validation'][0]['context'])
    assert fit_authorization_prior(changed) == prior
    two = [dict(allowed=[True, True, False], probability=.9),
           dict(allowed=[True, False, False], probability=.1)]
    scenarios = authorization_scenarios(two, 3)
    assert len(scenarios) == 8
    assert sum(prob for prob, _ in scenarios) == pytest.approx(1.)
    assert sorted(prob for prob, _ in scenarios)[-1] == pytest.approx(.9**3)
    assert sum(prob for prob, patterns in scenarios if not patterns[0][1]) == pytest.approx(.1)


def test_quality_guard_cannot_trade_away_current_quality_or_feasibility():
    from wmsched_llm.multinode.planning import quality_safe_mask
    forecast = dict(latency_s=torch.tensor([1., .3, 3.]), quality_prob=torch.tensor([.9, .7, .95]))
    allowed = torch.ones(3, dtype=torch.bool)
    safe = quality_safe_mask(forecast, allowed, 2.)
    assert safe.tolist() == [True, False, False]
    assert allowed.all()
    # A higher quality action that remains feasible may still improve the future.
    forecast['latency_s'][2] = 1.5
    assert quality_safe_mask(forecast, allowed, 2.).tolist() == [False, False, True]


def test_busy_queue_overlaps_inbound_network_time_like_executor():
    from wmsched_llm.multinode.planning import beam_values
    forecast = dict(latency_s=torch.tensor([7., 1.]), quality_prob=torch.tensor([1., .95]))
    future = [dict(interval_s=0., deadline_s=7.5, service_s=[1., 1.], quality=[1., 1.],
                   allowed=[True, False], rtt_s=[2., 0.])]
    scores = beam_values(forecast, torch.ones(2, dtype=torch.bool), [5., 0.], [0, 1],
                         [1., 1.], 10., future, elapsed_s=0.)
    assert scores.tolist() == pytest.approx([1.8233333333, 2.8216666667])
    assert int(scores.argmax()) == 1


def test_authorization_tree_cannot_anticipate_later_permissions():
    from wmsched_llm.multinode.planning import nonanticipating_values
    forecast = dict(latency_s=torch.zeros(2), quality_prob=torch.tensor([.8, 1.]))
    future = [dict(interval_s=dt, deadline_s=1., service_s=[3., 1.], quality=[1., 1.],
                   allowed=[True, True], available=[True, True], rtt_s=[0., 0.]) for dt in (.5, .5, 10.)]
    prior = [dict(allowed=[True, True], probability=.5), dict(allowed=[True, False], probability=.5)]
    scores = nonanticipating_values(forecast, torch.ones(2, dtype=torch.bool), [0., 0.],
        [0, 1], [1., 1.], 10., future, prior, elapsed_s=0.)
    assert scores.tolist() == pytest.approx([3.2875, 3.25])
    assert int(scores.argmax()) == 0
