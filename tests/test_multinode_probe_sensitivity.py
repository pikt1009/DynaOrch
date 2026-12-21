import copy

import pytest
import torch

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing import setup


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


def test_scenario_predictions_are_causal_and_do_not_commit_history(predictor_case):
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.session import MultiNodeSession
    data, _, _, path = predictor_case
    predictor = FrozenNodePredictor(data, 'fixture-data', path)
    ep = data['episodes']['validation'][0]
    session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    session.begin_decision(enable_probe=False)
    current = session.state()[12:17]
    expected = predictor.predict(session)
    before = predictor.h.clone(), predictor.z.clone(), predictor.pending['h'].clone()
    forecasts = predictor.scenarios(session, torch.stack([current, current]))
    for key in expected:
        assert torch.allclose(forecasts[key][0], expected[key], atol=2e-6, rtol=1e-6)
    assert torch.equal(before[0], predictor.h) and torch.equal(before[1], predictor.z)
    assert torch.equal(before[2], predictor.pending['h'])
    other = copy.deepcopy(ep)
    other['stage2_probabilities'][:] = torch.tensor([0., 0., 0., 0., 1.])
    other['probe_latency_s'] *= 100.
    other['quality'][:] = 1.-other['quality']
    changed = MultiNodeSession(other, data['catalog'], data['nodes'], data['config'])
    changed.begin_decision(enable_probe=False)
    second = predictor.scenarios(changed, torch.stack([current, current]))
    assert all(torch.equal(forecasts[key], second[key]) for key in forecasts)


def test_probe_is_skipped_when_target_stable_or_estimated_cost_exceeds_gain():
    from wmsched_llm.multinode.routing import probe_sensitivity_decision
    forecast = dict(latency_s=torch.tensor([1., 1., 0.]),
        quality_prob=torch.tensor([.6, .6, 0.]), constraint_prob=torch.tensor([.5, .5, 1.]))
    scenarios = dict(latency_s=torch.tensor([[1., 1., 0.], [1., 1., 0.]]),
        quality_prob=torch.tensor([[.95, .1, 0.], [.1, .95, 0.]]),
        constraint_prob=torch.tensor([[.05, .9, 1.], [.9, .05, 1.]]))
    allowed = torch.tensor([True, True, False])
    args = forecast, scenarios, torch.tensor([.5, .5]), allowed, 10.
    yes = probe_sensitivity_decision(*args, probe_cost_s=1.)
    assert yes['allow'] and yes['estimated_gain'] > 0
    no = probe_sensitivity_decision(*args, probe_cost_s=100.)
    assert not no['allow'] and no['reason'] == 'insufficient_gain'
    stable = {key: value[:1].expand(2, -1) for key, value in scenarios.items()}
    no = probe_sensitivity_decision(forecast, stable, torch.tensor([.5, .5]), allowed, 10., probe_cost_s=0.)
    assert not no['allow'] and no['reason'] == 'stable_target'


def test_sensitive_gate_preserves_forced_refusal_and_no_probe_overrides():
    from wmsched_llm.multinode.routing import rollout, routing_metrics
    data, norm, router, cfg = setup()
    cfg.update(probe_mode='decision_sensitive')
    ep = copy.deepcopy(data['episodes']['validation'][0])
    ep['allowed_nodes'] = [[] for _ in ep['context']]
    rows, _ = rollout(router, data, [ep], None, norm, cfg, method='none', sampling=False, seed=1)
    assert routing_metrics(rows)['authorization_violations'] == 0
    assert all(not row['probe_attempted'] for row in rows)
    assert all(row['probe_decision_mode'] == 'decision_sensitive' for row in rows)


def test_positive_gate_executes_and_bills_one_probe_without_double_decision_cost():
    from wmsched_llm.multinode.routing import routing_gate
    from wmsched_llm.multinode.session import MultiNodeSession
    data, _, _, cfg = setup()
    cfg.update(probe_mode='decision_sensitive')
    ep = copy.deepcopy(data['episodes']['validation'][0])
    ep['private_requests'] = [False]*3
    ep['context'][:, 9] = 20.
    session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    session.env.ready = [0., 0.]

    class Forecasts:
        def predict(self, session):
            return dict(latency_s=torch.tensor([1., 1., 0.]), quality_prob=torch.tensor([.6, .6, 0.]),
                        constraint_prob=torch.tensor([.5, .5, 1.]))

        def scenarios(self, session, probabilities):
            quality = torch.tensor([[.95, .1, 0.], [.1, .95, 0.], [.95, .1, 0.],
                                    [.1, .95, 0.], [.95, .1, 0.]])
            return dict(latency_s=torch.tensor([[1., 1., 0.]]*5), quality_prob=quality,
                        constraint_prob=1-quality)

    gate = routing_gate(session, data, Forecasts(), cfg, method='rssm')
    assert gate['probe_attempted'] and gate['probe_status'] == 'used'
    assert gate['probe_estimated_gain'] > 0
    assert session.env.probe_count == 1
    assert session.env.now == pytest.approx(data['config']['decision_cost_s']+.5)
