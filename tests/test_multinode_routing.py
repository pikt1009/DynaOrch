import copy

import pytest
import torch

from tests.test_multinode_residual import prepared
from wmsched_llm.routing.grpo import GRPORouter
from wmsched_llm.world_model.features import RunningNormalizer


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


def setup():
    data = prepared()
    n = len(data['state_names'])
    norm = RunningNormalizer(n).fit(data['batches']['train']['state'].reshape(-1, n))
    torch.manual_seed(8)
    router = GRPORouter(n+3*len(data['actions']), len(data['actions']), hidden_dim=8)
    cfg = dict(group_size=4, exploration_epsilon=.2)
    return data, norm, router, cfg


def test_no_probe_never_uses_stage2_and_future_labels_do_not_affect_earlier_actions():
    from wmsched_llm.multinode.routing import rollout
    data, norm, router, cfg = setup()
    ep = data['episodes']['validation'][0]
    changed = copy.deepcopy(ep)
    changed['stage2_probabilities'][:] = torch.tensor([0., 0., 0., 0., 1.])
    changed['quality'][-1] = 1.-changed['quality'][-1]
    results = [rollout(router, data, [item], None, norm, cfg, method='none',
        sampling=True, seed=2026, enable_probe=False) for item in (ep, changed)]
    a, b = results[0][1], results[1][1]
    assert torch.equal(a['states'], b['states'])
    assert torch.equal(a['actions'], b['actions'])
    assert all(not row['used_probe'] and not row['probe_attempted'] for row in results[0][0])


def test_trajectory_groups_have_independent_queues_and_executed_returns():
    from wmsched_llm.multinode.routing import collect_groups, reward
    data, norm, router, cfg = setup()
    rows, batch = collect_groups(router, data, data['episodes']['train'], None, norm, cfg,
                                 method='none', seed=2026, enable_probe=False)
    assert len(rows) == 12
    assert batch['group_ids'].unique().tolist() == [0]
    for sample in range(4):
        selected = [row for row in rows if row['trajectory_sample'] == sample]
        assert len(selected) == 3
        assert batch['rewards'][sample*3:sample*3+3].tolist() == pytest.approx([sum(map(reward, selected))/3]*3)
        assert selected[0]['routing_at_s'] == pytest.approx(rows[0]['routing_at_s'])
    assert batch['actions'].reshape(4, 3).unique(dim=0).shape[0] > 1
    loss = router.compute_loss(**{k: batch[k] for k in ('states', 'actions', 'action_masks', 'rewards', 'group_ids', 'old_log_probs')},
                               exploration_epsilon=cfg['exploration_epsilon'])['total_loss']
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in router.policy_net.parameters())


def test_refusals_stay_in_denominator_and_unauthorized_probes_are_blocked():
    from wmsched_llm.multinode.routing import rollout, routing_metrics
    data, norm, router, cfg = setup()
    ep = copy.deepcopy(data['episodes']['validation'][0])
    ep['allowed_nodes'] = [[] for _ in ep['context']]
    rows, _ = rollout(router, data, [ep], None, norm, cfg, method='none', sampling=False, seed=1)
    report = routing_metrics(rows)
    assert report['requests'] == report['rejected_requests'] == 3
    assert report['joint_satisfaction_rate'] == report['quality_success_rate'] == 0.
    assert report['authorization_violations'] == report['probe_attempts'] == 0
    assert all(row['joint_action'] == len(data['actions'])-1 for row in rows)


def test_candidate_forecasts_change_policy_inputs_and_control_selection_is_train_only():
    from wmsched_llm.multinode.routing import select_fixed_per_node, control_rollouts
    data, _, _, cfg = setup()
    before = select_fixed_per_node(data, cfg)
    changed = copy.deepcopy(data)
    changed['episodes']['validation'][0]['quality'][:] = 0
    changed['episodes']['validation'][0]['inference_s'] *= 50
    assert before == select_fixed_per_node(changed, cfg)
    controls = control_rollouts(data, data['episodes']['validation'], cfg, before)
    assert set(controls) == {'analytic_greedy', 'train_selected_fixed_per_node'}
    assert all(value['metrics']['requests'] == 3 for value in controls.values())
    assert all(value['metrics']['authorization_violations'] == 0 for value in controls.values())


def test_target_changes_are_not_labeled_as_request_forwarding():
    from wmsched_llm.multinode.routing import rollout, routing_metrics
    data, norm, router, cfg = setup()
    rows, _ = rollout(router, data, data['episodes']['validation'], None, norm, cfg,
                      method='none', sampling=False, seed=1, enable_probe=False)
    base = rows[0]
    synthetic = [dict(base, node_id='n0', instance_key='a', forwarded=False),
                 dict(base, node_id='n0', instance_key='b', forwarded=True),
                 dict(base, node_id='n1', instance_key='c', forwarded=True),
                 dict(base, node_id='n1', instance_key='c', forwarded=False)]
    metrics = routing_metrics(synthetic)
    assert 'request_forward_count' not in metrics
    assert metrics['request_target_changes'] == 2
    assert metrics['cross_node_target_changes'] == 1
    assert metrics['same_node_configuration_changes'] == 1
    independent = [dict(base, node_id='n0', instance_key='a', forwarded=False, trajectory_group=0, trajectory_sample=0),
                   dict(base, node_id='n1', instance_key='b', forwarded=True, trajectory_group=0, trajectory_sample=0),
                   dict(base, node_id='n0', instance_key='a', forwarded=False, trajectory_group=0, trajectory_sample=1)]
    assert routing_metrics(independent)['cross_node_target_changes'] == 1
