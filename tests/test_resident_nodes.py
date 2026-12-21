import copy

import pytest
import torch

from tests.test_routing_replay import episode, catalog


def spec():
    return [dict(id='left', instances=[0], memory_budget_mb=1500.,
                 service_multiplier=1., network_rtt_s=0., probe_access=True),
            dict(id='right', instances=[1], memory_budget_mb=2500.,
                 service_multiplier=1., network_rtt_s=.1, probe_access=True)]


def environment(nodes=None):
    from wmsched_llm.routing.resident_nodes import ResidentNodeEnvironment
    cat = catalog()
    cat['memory_budget_mb'] = 4000.
    cat['max_probe_fraction'] = 1.
    return ResidentNodeEnvironment(episode(), cat, nodes or spec(), probe_queue_budget_s=1.2)


def test_node_queues_are_independent_and_forwarding_does_not_reload():
    env = environment()
    a = env.step((0, 0))
    assert env.node_state(0)[0] == 1
    b = env.step((1, 1))
    assert a['inference_s'] == pytest.approx(1.)
    assert b['start_s'] == pytest.approx(.3)
    assert b['switch_s'] == 0 and not b['switched']
    assert b['forwarded']
    assert env.initial_load_cost_s == pytest.approx(.5)


def test_summed_resident_memory_and_unknown_actions_are_rejected():
    nodes = spec()
    nodes[0]['instances'] = [0, 1]
    with pytest.raises(ValueError, match='resident memory'):
        environment(nodes)
    env = environment()
    with pytest.raises(ValueError, match='resident'):
        env.step((0, 1))


def test_probe_is_queued_billed_and_only_then_exposes_stage2():
    env = environment()
    env.step((0, 0))
    assert env.probe_status() == 'eligible'
    old = env.node_state(0)[12:].clone()
    assert env.maybe_probe()
    assert env.now == pytest.approx(1.7)
    assert not torch.equal(old, env.node_state(0)[12:])
    row = env.step((1, 1))
    assert row['probe_s'] == pytest.approx(.5)
    assert row['probe_wait_s'] == pytest.approx(1.1)
    assert row['latency_s'] >= row['probe_s'] + row['probe_wait_s']
    assert env.probe_count == 1


def test_probe_timeout_never_reveals_unfinished_features():
    env = environment()
    env.episode['probe_latency_s'][0] = 5.
    env.catalog['probe_budget_s'] = .2
    old = env.node_state(0)[12:].clone()
    assert not env.maybe_probe()
    assert env.probe_count == 1
    assert env.probe_results[0]['status'] == 'timeout'
    assert torch.equal(env.node_state(0)[12:], old)
    assert env.now == pytest.approx(.4)


def test_current_outcomes_cannot_change_routing_state_or_estimates():
    a, b = environment(), environment()
    b.episode['inference_s'][0] *= 10
    b.episode['quality'][0] = 0
    assert torch.equal(a.node_state(0), b.node_state(0))
    assert a.estimates() == b.estimates()
    assert a.step((0, 0))['finish_s'] != b.step((0, 0))['finish_s']


def test_privacy_and_disabled_probe_never_expose_features():
    env = environment()
    env.nodes[0]['probe_access'] = False
    assert env.probe_status() == 'not_resident_or_unhealthy'
    assert not env.maybe_probe()
    assert not env.probed
    env = environment()
    env.episode['probe_eligible'][:] = False
    assert env.probe_status() == 'confidence_or_task_guard'


def test_drain_waits_for_all_nodes_not_last_dispatch():
    env = environment()
    env.episode['inference_s'][0, 0] = 100.
    env.step((0, 0))
    env.step((1, 1))
    env.step((1, 1))
    env.drain()
    assert env.now == pytest.approx(100.2)


def test_legacy_probe_cannot_exceed_reserved_budget_or_expose_timeout_output():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep, cat = episode(), catalog()
    cat['max_probe_fraction'] = 1.
    ep['arrivals'] = torch.tensor([0., 3., 4., 8.], dtype=torch.float64)
    ep['probe_latency_s'][1] = 5.
    env = RoutingEnvironment(ep, cat)
    env.step(0)
    before = env.state()[12:].clone()
    assert not env.maybe_probe()
    assert env.now == pytest.approx(4.)
    assert torch.equal(before, env.state()[12:])
    assert env.step(0)['probe_s'] == pytest.approx(1.)


def test_stage2_quality_fit_uses_training_branch_and_ignores_validation():
    from tests.test_service_trajectory import case
    from wmsched_llm.routing.residency_audit import branch_quality_fits
    data = case()
    fits = branch_quality_fits(data, 1.)
    data['episodes']['validation'][0]['quality'][:] = 0
    data['episodes']['validation'][0]['stage2_probabilities'][:] = .2
    changed = branch_quality_fits(data, 1.)
    for first, second in zip(fits, changed):
        assert torch.equal(first['weights']['gsm8k'], second['weights']['gsm8k'])


def test_diagnostic_probe_task_gate_does_not_force_probe_or_change_labels():
    from tests.test_service_trajectory import case
    from wmsched_llm.routing.residency_audit import branch_quality_fits, replay
    data = case()
    cfg = dict(probe_budget_s=1., probe_queue_budget_s=2., deadline_softness_s=1.,
               joint_weight=1., quality_weight=.5, latency_weight=.1, switch_weight=.05)
    rows, report = replay(data, spec(), branch_quality_fits(data, 1.), cfg,
                          phase='validation', probe_tasks=set())
    assert not any(row['used_probe'] for row in rows)
    assert report['validation']['probe_attempts'] == 0
    assert {row['probe_status'] for row in rows} == {'disabled'}


def test_underestimated_probe_wait_cannot_expose_features_after_deadline():
    env = environment()
    env.catalog['mean_service_s'][:] = .05
    env.episode['context'][1, 9] = 1.5
    env.step((0, 0))
    assert env.probe_status() == 'eligible'
    assert not env.maybe_probe()
    assert 1 not in env.probed
    assert env.now <= 1.6 + 1e-6


def test_probe_queue_timeout_bills_round_trip_network():
    env = environment()
    env.nodes[0]['network_rtt_s'] = .4
    env.probe_queue_budget_s = .5
    env.catalog['mean_service_s'][:] = .05
    env.step((0, 0))
    assert env.probe_status() == 'eligible'
    assert not env.maybe_probe()
    assert env.probe_results[1]['status'] == 'queue_timeout'
    assert env.now == pytest.approx(1.)
