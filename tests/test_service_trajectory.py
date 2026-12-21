import copy

import pytest
import torch

from tests.test_routing_replay import episode, catalog
from tests.test_routing_replay import routing_case
from wmsched_llm.routing.replay import RoutingEnvironment


def case():
    ep, spec = episode(), catalog()
    ep['offered_load'] = .9
    spec['memory_budget_mb'] = 4000.
    ep['inference_s'][:] = torch.tensor([3., 5.])
    other = copy.deepcopy(ep)
    other['request_ids'] = ['v_' + item for item in other['request_ids']]
    return dict(catalog=spec, episodes={'train': [ep], 'validation': [other]}, provenance={})


def test_service_fit_uses_unique_training_requests_and_not_validation():
    from wmsched_llm.routing.service_time import fit_service_times, estimate_service_s
    data = case()
    fit = fit_service_times(data)
    changed = copy.deepcopy(data)
    changed['episodes']['train'].append(copy.deepcopy(changed['episodes']['train'][0]))
    changed['episodes']['validation'][0]['inference_s'] *= 100
    other = fit_service_times(changed)
    assert fit['unique_training_requests'] == 3
    assert torch.equal(fit['tasks']['gsm8k']['weights'], other['tasks']['gsm8k']['weights'])
    spec = dict(data['catalog'], service_model=fit)
    assert torch.allclose(estimate_service_s(data['episodes']['train'][0]['context'][0], spec), torch.tensor([3., 5.]))


def test_queue_work_changes_without_changing_measured_execution():
    from wmsched_llm.routing.service_time import fit_service_times
    data = case()
    old = RoutingEnvironment(data['episodes']['train'][0], data['catalog'])
    new = RoutingEnvironment(data['episodes']['train'][0], dict(data['catalog'], service_model=fit_service_times(data)))
    before, after = old.step(0), new.step(0)
    assert before['finish_s'] == after['finish_s']
    assert new.state()[1] > old.state()[1]
    assert after['estimated_s'] == pytest.approx(3.2)
    while not new.done:
        new.step(0)
    assert new.observation().shape == (17,)
    assert new.observation()[0] > 0
    with pytest.raises(RuntimeError):
        new.state()


def test_current_true_duration_is_not_used_in_service_estimation():
    from wmsched_llm.routing.service_time import fit_service_times
    data = case()
    spec = dict(data['catalog'], service_model=fit_service_times(data))
    first = RoutingEnvironment(data['episodes']['validation'][0], spec)
    modified = copy.deepcopy(data['episodes']['validation'][0])
    modified['inference_s'][0] *= 100
    other = RoutingEnvironment(modified, spec)
    assert torch.equal(first.service_times(), other.service_times())
    assert first.step(0)['estimated_s'] == other.step(0)['estimated_s']


def test_teacher_rebuild_preserves_execution_labels_and_arrivals():
    from wmsched_llm.routing.refine import rebuild_teacher_batches
    data = case()
    batches = {}
    for phase, episodes in data['episodes'].items():
        ep = episodes[0]
        env = RoutingEnvironment(ep, data['catalog'])
        states, records = [], []
        for action in [0, 1, 0]:
            states.append(env.state())
            records.append(env.step(action))
        batches[phase] = dict(state=torch.stack(states)[None],
            action=torch.nn.functional.one_hot(torch.tensor([[0, 1, 0]]), 2).float(),
            latency=torch.tensor([[[r['latency_s']] for r in records]]).log1p(),
            quality=torch.tensor([[[r['quality']] for r in records]]))
    anchor = dict(batches=batches, config={}, registry=data['catalog']['registry'], provenance={})
    old = copy.deepcopy(data)
    updated, refreshed = rebuild_teacher_batches(data, anchor)
    for phase in ('train', 'validation'):
        batch = updated['batches'][phase]
        assert torch.allclose(batch['latency'], batches[phase]['latency'])
        assert torch.equal(batch['quality'], batches[phase]['quality'])
        assert batch['state'][0, 1, 1] > batches[phase]['state'][0, 1, 1]
        assert torch.equal(refreshed['episodes'][phase][0]['arrivals'], old['episodes'][phase][0]['arrivals'])
        assert torch.equal(refreshed['episodes'][phase][0]['inference_s'], old['episodes'][phase][0]['inference_s'])
    assert updated['queue_work_contract'] == refreshed['catalog']['queue_work_contract']


def test_trajectory_groups_receive_executed_episode_returns_without_oracle(monkeypatch):
    from wmsched_llm.routing import train
    from wmsched_llm.routing.grpo import GRPORouter
    from wmsched_llm.world_model.features import RunningNormalizer
    data = case()
    ep = data['episodes']['train'][0]
    ep['quality'][:] = 1.
    cfg = dict(group_size=3, particles=1, exploration_epsilon=.1,
               joint_weight=1., quality_weight=.5, latency_weight=.1, switch_weight=.05)
    router = GRPORouter(state_dim=17, action_dim=2, hidden_dim=8)
    def forbidden(*args):
        pytest.fail('Trajectory feedback must execute sampled causal trajectories, not use counterfactual answer selection')
    monkeypatch.setattr(RoutingEnvironment, 'counterfactual', forbidden)
    records, batch = train.collect_trajectory_groups(router, data, [ep], None, RunningNormalizer(17), None, cfg,
        method='none', seed=2026, enable_probe=False)
    assert len(records) == 9
    assert batch['group_ids'].unique().tolist() == [0]
    for sample in range(3):
        rows = records[sample*3:(sample+1)*3]
        expected = sum(train._reward(row, cfg) for row in rows)/3
        assert batch['rewards'][sample*3:(sample+1)*3].tolist() == pytest.approx([expected]*3)
    changed = copy.deepcopy(ep)
    changed['quality'][-1] = 0
    _, other = train.collect_trajectory_groups(router, data, [changed], None, RunningNormalizer(17), None, cfg,
        method='none', seed=2026, enable_probe=False)
    assert torch.equal(batch['actions'].reshape(3, 3)[:, :2], other['actions'].reshape(3, 3)[:, :2])
    assert not torch.equal(batch['rewards'], other['rewards'])


def test_refinement_pipeline_rebinds_checkpoint_and_reproduces_frozen(routing_case, tmp_path):
    import yaml
    from wmsched_llm.routing import prepare, refine
    from wmsched_llm.world_model.replay import sha256
    source_dir = tmp_path/'source-routing'
    prepare.run(prepare.build_parser().parse_args(['--config', str(routing_case), '--out-dir', str(source_dir)]))
    source_hash = sha256(source_dir/'routing.pt')
    cfg = yaml.safe_load(routing_case.read_text())
    cfg.update(scoring_protocol='shared_quality_reward_v2', initialization='train_static', static_prior_margin=0.,
        training_feedback='trajectory_return_v1', exploration_epsilon=.1, resource_calibration_episodes=2,
        quality_ridge=1., resource_ridge=10., world_model_training=dict(epochs=1, batch_size=2,
            hidden_dim=8, latent_dim=3, beta=.01, learning_rate=.001, patience=2, cpu_threads=1))
    config_path = tmp_path/'refinement.yaml'
    config_path.write_text(yaml.safe_dump(cfg))
    report = refine.run(refine.build_parser().parse_args(['--source-routing', str(source_dir/'routing.pt'),
        '--config', str(config_path), '--out-dir', str(tmp_path/'refined'), '--device', 'cpu']))
    assert sha256(source_dir/'routing.pt') == source_hash
    assert all(report['frozen_checks'].values())
    assert report['routing']['training_feedback'] == 'trajectory_return_v1'
    assert report['routing']['queue_work_contract'] == report['queue_work_contract']


def test_changed_queue_fit_rejects_old_world_model(routing_case, tmp_path):
    from wmsched_llm.routing import prepare, train
    from wmsched_llm.routing.service_time import fit_service_times
    path = tmp_path/'binding-source'
    prepare.run(prepare.build_parser().parse_args(['--config', str(routing_case), '--out-dir', str(path)]))
    data = torch.load(path/'routing.pt', weights_only=True)
    data['catalog']['service_model'] = fit_service_times(data)
    with pytest.raises(ValueError, match='queue-work contract'):
        train._load_frozen(data, 'cpu')


def test_teacher_memory_violation_is_replayed_but_never_online_allowed():
    data = case()
    data['catalog']['memory_budget_mb'] = 1500.
    env = RoutingEnvironment(data['episodes']['train'][0], data['catalog'])
    with pytest.raises(ValueError, match='Unavailable'):
        env.step(1)
    row = env.step(1, teacher_only_allow_memory_violation=True)
    assert row['quality'] == 0
    assert row['joint_satisfied'] == 0
    assert env.observation()[3] > 1


def test_teacher_rebuild_preserves_authoritative_boundary_constraint_label():
    from wmsched_llm.routing.refine import rebuild_teacher_batches
    data = case()
    data['catalog']['load_s'][:] = 0
    data['catalog']['switch_s'][:] = 0
    batches = {}
    for phase, episodes in data['episodes'].items():
        ep = episodes[0]
        ep['context'][:, 9] = 1.
        ep['inference_s'][:] = 1.
        ep['quality'][:] = 1.
        env = RoutingEnvironment(ep, data['catalog'])
        states, records = [], []
        for _ in range(3):
            states.append(env.state())
            records.append(env.step(0))
        # The original precise measurement was just over the deadline; its
        # float32 duration rounded down. The original binary label is authoritative.
        violation = torch.tensor([[[1.], [1.], [0.]]])
        batches[phase] = dict(state=torch.stack(states)[None],
            action=torch.nn.functional.one_hot(torch.tensor([[0, 0, 0]]), 2).float(),
            latency=torch.tensor([[[r['latency_s']] for r in records]]).log1p(),
            quality=torch.ones(1, 3, 1), constraint_violation=violation)
    anchor = dict(batches=batches, config={}, registry=data['catalog']['registry'], provenance={})
    updated, _ = rebuild_teacher_batches(data, anchor)
    for phase in batches:
        assert torch.equal(updated['batches'][phase]['constraint_violation'], batches[phase]['constraint_violation'])
