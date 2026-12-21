import copy
import json

import pytest
import torch

from tests.test_service_trajectory import case


def config():
    return dict(seed=2026, cpu_threads=1, service_ridge=10., quality_ridge=1.,
        decision_cost_s=.04, probe_budget_s=1., probe_queue_budget_s=2.,
        probe_tasks=['gsm8k', 'mbpp'], privacy_fraction=.3,
        trusted_node_ids=['left'], teacher_modes=['queue_aware', 'explore'],
        placement=[dict(id='left', instances=['a'], memory_budget_mb=1500.,
                        service_multiplier=1., network_rtt_s=0., probe_access=True),
                   dict(id='right', instances=['b'], memory_budget_mb=2500.,
                        service_multiplier=1., network_rtt_s=.1, probe_access=True)],
        joint_weight=1., quality_weight=.5, latency_weight=.1, switch_weight=.05,
        deadline_softness_s=1., epochs=2, batch_size=2, hidden_dim=8,
        latent_dim=3, beta=.01, learning_rate=.001, patience=2)


def test_joint_state_is_causal_and_privacy_masks_both_dispatch_and_probe():
    from wmsched_llm.multinode.session import MultiNodeSession, resolve_nodes
    data, cfg = case(), config()
    cfg['privacy_fraction'] = 1.
    cfg['trusted_node_ids'] = ['right']
    nodes = resolve_nodes(data['catalog'], cfg)
    session = MultiNodeSession(data['episodes']['train'][0], data['catalog'], nodes, cfg)
    changed = copy.deepcopy(data['episodes']['train'][0])
    changed['quality'][0] = 0.
    changed['inference_s'][0] *= 100
    other = MultiNodeSession(changed, data['catalog'], nodes, cfg)
    assert torch.equal(session.state(), other.state())
    assert session.mask().tolist() == [False, True, False]
    assert session.env.probe_status() == 'probe_forbidden'
    assert not session.env.maybe_probe()
    with pytest.raises(ValueError, match='masked'):
        session.step(0)
    assert session.step(1)['safety_violation'] == 0


def test_feedback_contains_resource_telemetry_not_next_prompt_or_labels():
    from wmsched_llm.multinode.session import MultiNodeSession, resolve_nodes
    data, cfg = case(), config()
    cfg['privacy_fraction'] = 0.
    session = MultiNodeSession(data['episodes']['train'][0], data['catalog'], resolve_nodes(data['catalog'], cfg), cfg)
    session.step(0)
    before = session.feedback()
    session.env.episode['context'][1, 6:10] = 99.
    session.env.episode['context'][1, 12:] = .2
    session.env.episode['quality'][1] = 0
    assert torch.equal(before, session.feedback())
    for node in range(2):
        assert before[node*17 + 6:node*17 + 10].eq(0).all()
        assert before[node*17 + 12:node*17 + 17].eq(0).all()


def test_no_authorized_node_is_explicit_refusal_not_cloud_fallback():
    from wmsched_llm.multinode.session import MultiNodeSession, resolve_nodes
    data, cfg = case(), config()
    ep = data['episodes']['train'][0]
    ep['allowed_nodes'] = [[] for _ in ep['context']]
    session = MultiNodeSession(ep, data['catalog'], resolve_nodes(data['catalog'], cfg), cfg)
    assert session.mask().tolist() == [False, False, True]
    row = session.step(2)
    assert row['rejected'] and row['quality'] == row['joint_satisfied'] == 0
    assert session.env.cursor == 1


def test_prepare_shapes_train_only_fits_and_no_validation_contamination():
    from wmsched_llm.multinode.prepare import build_dataset
    data, cfg = case(), config()
    prepared, _ = build_dataset(data, cfg)
    changed = copy.deepcopy(data)
    changed['episodes']['validation'][0]['quality'][:] = 0
    changed['episodes']['validation'][0]['inference_s'] *= 10
    second, _ = build_dataset(changed, cfg)
    assert prepared['schema'] == 'multinode_world_model_v1'
    assert prepared['batches']['train']['state'].shape == (2, 3, 40)
    assert prepared['batches']['train']['action'].shape == (2, 3, 3)
    for key in ('state', 'action', 'quality', 'latency'):
        assert torch.equal(prepared['batches']['train'][key], second['batches']['train'][key])
    assert prepared['safety_audit']['violations'] == 0
    assert prepared['contract_hash'] == second['contract_hash']


def test_cpu_training_and_frozen_check_are_identical_and_bound(tmp_path):
    import yaml
    from wmsched_llm.multinode.prepare import build_dataset
    from wmsched_llm.multinode import train
    data, cfg = case(), config()
    payload, _ = build_dataset(data, cfg)
    path = tmp_path/'replay.pt'
    torch.save(payload, path)
    conf = tmp_path/'config.yaml'
    conf.write_text(yaml.safe_dump(cfg))
    args = train.build_parser().parse_args(['--config', str(conf), '--dataset', str(path),
        '--device', 'cpu', '--out-dir', str(tmp_path/'trained')])
    report = train.run(args)
    check = train.build_parser().parse_args(['--config', str(conf), '--dataset', str(path),
        '--device', 'cpu', '--evaluate-only', '--checkpoint', str(tmp_path/'trained/best.pt'),
        '--out-dir', str(tmp_path/'frozen')])
    frozen = train.run(check)
    assert report['metrics'] == frozen['metrics']
    assert frozen['weights_updated'] is False
    assert frozen['safety_audit']['violations'] == 0
    assert (tmp_path/'frozen/manifest.json').exists()
    payload['contract_hash'] = 'tampered'
    torch.save(payload, path)
    check.out_dir = str(tmp_path/'invalid')
    with pytest.raises(ValueError, match='contract|Checkpoint'):
        train.run(check)


def test_masked_posterior_ignores_exogenous_observation_offsets():
    from wmsched_llm.world_model.trainer import _sequence_pass
    from wmsched_llm.world_model.rssm import RSSM
    from wmsched_llm.world_model.features import RunningNormalizer
    torch.manual_seed(1)
    model = RSSM(state_dim=4, observation_dim=4, action_dim=2, hidden_dim=8, latent_dim=3)
    batch = dict(state=torch.ones(1, 2, 4), observation=torch.zeros(1, 2, 4),
        action=torch.tensor([[[1., 0.], [0., 1.]]]), queue_state=torch.zeros(1, 2, 1),
        resource_state=torch.zeros(1, 2, 3), quality=torch.ones(1, 2, 1),
        latency=torch.ones(1, 2, 1), constraint_violation=torch.zeros(1, 2, 1))
    norm = RunningNormalizer(4).fit(batch['state'].reshape(-1, 4))
    mask = torch.tensor([True, False, False, False])
    first = _sequence_pass(model, batch, norm, seed=1, training=False, observation_mask=mask)
    batch['observation'][..., 1:] = 1e9
    second = _sequence_pass(model, batch, norm, seed=1, training=False, observation_mask=mask)
    assert torch.equal(first[0], second[0])
    assert all(torch.equal(first[1][key], second[1][key]) for key in first[1])


@pytest.mark.parametrize('recorded', [None, 'wrong-cache'])
def test_training_rejects_missing_or_wrong_pinned_source_hash(recorded):
    from wmsched_llm.multinode.prepare import build_dataset
    from wmsched_llm.multinode.train import validate_dataset
    cfg = config()
    data, _ = build_dataset(case(), cfg)
    cfg['source_replay_sha256'] = 'expected-cache'
    if recorded is not None:
        data['source_replay_sha256'] = recorded
    with pytest.raises(ValueError, match='source replay'):
        validate_dataset(data, cfg)
