import copy

import pytest
import torch
import yaml

from tests.test_multinode_routing import setup
from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments
from tests.test_quality_constrained_teacher import teacher_case
from wmsched_llm.multinode.session import MultiNodeSession


def case():
    data, config = teacher_case()
    config.update(quality_guard=True, method='analytic')
    ep = data['episodes']['train'][0]
    session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    forecast = dict(quality_prob=torch.tensor([.6, .9, 0.]))
    return data, config, session, forecast


def test_guard_filters_lower_quality_but_preserves_ties_and_reference():
    from wmsched_llm.multinode.routing import quality_action_mask
    data, config, session, forecast = case()
    mask, audit = quality_action_mask(session, data, forecast, config)
    assert mask.tolist() == [False, True, False]
    assert audit['quality_guard_reference_action'] == 1
    assert audit['quality_guard_blocked_actions'] == 1
    forecast['quality_prob'][0] = .9
    assert quality_action_mask(session, data, forecast, config)[0].tolist() == [True, True, False]
    forecast['quality_prob'][0] = .95
    assert quality_action_mask(session, data, forecast, config)[0][0]


def test_guard_uses_authorized_reference_and_never_unmasks_forbidden_node():
    from wmsched_llm.multinode.routing import quality_action_mask
    data, config, session, forecast = case()
    ep = copy.deepcopy(session.env.episode)
    ep['private_requests'] = [True]*len(ep['datasets'])
    data['config']['trusted_node_ids'] = [data['nodes'][0]['id']]
    private = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    mask, audit = quality_action_mask(private, data, forecast, config)
    assert mask.tolist() == [True, False, False]
    assert audit['quality_guard_reference_action'] == 0
    ep['allowed_nodes'] = [[] for _ in ep['datasets']]
    rejected = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    mask, audit = quality_action_mask(rejected, data, forecast, config)
    assert mask.tolist() == [False, False, True]
    assert audit['quality_guard_reference_action'] == 2


def test_guard_disabled_is_exact_legacy_and_does_not_read_forecast():
    from wmsched_llm.multinode.routing import quality_action_mask
    data, _, session, _ = case()
    mask, audit = quality_action_mask(session, data, {}, {})
    assert torch.equal(mask, session.mask())
    assert audit == {}


@pytest.mark.parametrize('values', [[float('nan'), .9, 0.], [1.1, .9, 0.], [.6, -.1, 0.]])
def test_guard_rejects_invalid_quality_predictions(values):
    from wmsched_llm.multinode.routing import quality_action_mask
    data, config, session, forecast = case()
    forecast['quality_prob'] = torch.tensor(values)
    with pytest.raises(ValueError, match='quality|Quality'):
        quality_action_mask(session, data, forecast, config)


def test_guard_does_not_read_gold_and_grpo_exploration_cannot_escape_it():
    from wmsched_llm.multinode.routing import rollout, routing_metrics
    data, norm, router, _ = setup()
    ep = copy.deepcopy(data['episodes']['train'][0])
    ep['private_requests'] = [False]*len(ep['datasets'])
    ep['allowed_nodes'] = [[n['id'] for n in data['nodes']] for _ in ep['datasets']]
    config = dict(quality_guard=True, exploration_epsilon=.99, enable_probe=False)
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.6, .9, 0.]
    with torch.no_grad():
        for param in router.policy_net.parameters():
            param.zero_()
        router.policy_net[-1].bias[0] = 100.
    rows, batch = rollout(router, data, [ep], None, norm, config, method='analytic',
                         sampling=True, seed=2026, enable_probe=False)
    assert batch['actions'].tolist() == [1]*len(rows)
    assert batch['action_masks'].tolist() == [[0., 1., 0.]]*len(rows)
    altered = copy.deepcopy(ep)
    altered['quality'] = 1.-altered['quality']
    rows2, batch2 = rollout(router, data, [altered], None, norm, config, method='analytic',
                           sampling=True, seed=2026, enable_probe=False)
    assert torch.equal(batch['actions'], batch2['actions'])
    assert torch.equal(batch['states'], batch2['states'])
    assert routing_metrics(rows)['quality_guard_prediction_violations'] == 0
    assert all(row['quality_guard_mask'][row['joint_action']] for row in rows2)


def test_teacher_and_control_calibration_share_the_same_guard_mask():
    from wmsched_llm.multinode.routing import teacher_batch, _control_rows
    data, norm, _, _ = setup()
    for ep in data['episodes']['train']:
        ep['private_requests'] = [False]*len(ep['datasets'])
        ep['allowed_nodes'] = [[n['id'] for n in data['nodes']] for _ in ep['datasets']]
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.6, .9, 0.]
    config = dict(quality_guard=True, enable_probe=False)
    batch = teacher_batch(data, None, norm, config, method='analytic')
    assert batch['actions'].tolist() == [1]*len(batch['actions'])
    assert batch['action_masks'].tolist() == [[0., 1., 0.]]*len(batch['actions'])
    rows = _control_rows(data, data['episodes']['train'], config)
    assert all(row['joint_action'] == 1 for row in rows)


def test_guard_checkpoint_is_bound_and_frozen_roundtrip(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser, teacher_batch
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.residual import (ResidualForecaster, base_state_digest,
        base_predictor_digest, REQUEST_QUALITY_PROTOCOL)
    from wmsched_llm.world_model.replay import sha256
    from wmsched_llm.world_model.features import RunningNormalizer
    common, predictor_path = arguments(tmp_path, predictor_case)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    for episodes in data['episodes'].values():
        for ep in episodes:
            ep['private_requests'] = [False]*len(ep['datasets'])
            ep['allowed_nodes'] = [[n['id'] for n in data['nodes']] for _ in ep['datasets']]
            ep['context'][:, 7] = torch.tensor([0., 1., 0.])
            ep['context'][:, 9] = 100.
            ep['arrivals'] = torch.tensor([0., 100., 200., 300.], dtype=torch.float64)
            ep['quality'].fill_(1.)
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.4, .8, 0.]
    torch.save(data, tmp_path/'data.pt')
    base = torch.load(predictor_path, weights_only=True)
    base['binding']['dataset_sha256'] = sha256(tmp_path/'data.pt')
    base['model_config'].update(quality_action_dim=3, quality_hidden_dim=8)
    model = ResidualForecaster(**base['model_config'])
    model.load_state_dict(base['model'], strict=False)
    # Known request-conditioned logits: q0=.5 for length 0 and >.99 for length 1;
    # q1=sigmoid(1) always. The TRAIN prior still prefers action 1 in both cases.
    with torch.no_grad():
        for param in model.request_quality.parameters():
            param.zero_()
        model.request_quality.net[0].weight[0, 1] = 1.
        model.request_quality.net[2].weight[0, 0] = 10.
        model.request_quality.prior_logits[:, 1] = 1.
    base['model'] = model.state_dict()
    base['request_quality_training'] = dict(protocol=REQUEST_QUALITY_PROTOCOL,
        base_state_sha256=base_state_digest(base['model']), base_predictor_sha256=base_predictor_digest(base))
    torch.save(base, predictor_path)
    path = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg.update(quality_guard=True, epochs=1, quality_constraint=True,
        quality_evaluation_reference='same_stream', quality_training_reference='same_stream',
        warmstart_teacher='quality_constrained', teacher_quality_source='world_model',
        warmstart_epochs=2, warmstart_learning_rate=.003, warmstart_batch_size=3)
    path.write_text(yaml.safe_dump(cfg))
    trained = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert trained['binding']['quality_guard_protocol'] == 'authorized_reference_predicted_quality_v1'
    assert trained['validation']['quality_guard_prediction_violations'] == 0
    assert trained['teacher_quality_calibration']['training_quality']['satisfied']
    bundle = FrozenNodePredictor(data, sha256(tmp_path/'data.pt'), predictor_path)
    norm = RunningNormalizer(len(data['state_names'])).fit(data['batches']['train']['state'].reshape(-1, len(data['state_names'])))
    teacher = teacher_batch(data, bundle, norm, cfg, method='rssm',
                            teacher_quality_state=trained['teacher_quality_calibration'])
    assert teacher['action_masks'].tolist() == [[0., 1., 0.], [1., 1., 0.], [0., 1., 0.]]
    from wmsched_llm.multinode.routing import rollout
    from wmsched_llm.routing.grpo import GRPORouter
    sampled, batch = rollout(GRPORouter(len(data['state_names'])+9, 3, hidden_dim=8), data,
        data['episodes']['train'], bundle, norm, dict(cfg, exploration_epsilon=.99),
        method='rssm', sampling=True, seed=2026, enable_probe=False)
    assert torch.equal(batch['action_masks'], teacher['action_masks'])
    assert all(row['quality_guard_mask'][row['joint_action']] for row in sampled)
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    for key, value in trained['validation'].items():
        if key != 'mean_decision_compute_ms':
            assert frozen['validation'][key] == value
    assert all('quality_guard_requests' not in metrics for metrics in trained['baselines'].values())
    with pytest.raises(ValueError, match='[Gg]uard|conflict'):
        run(build_parser().parse_args(common+['--evaluate-only', '--disable-quality-guard', '--checkpoint',
            str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'override')]))
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    saved['config']['quality_guard'] = False
    torch.save(saved, tmp_path/'tampered.pt')
    with pytest.raises(ValueError, match='binding'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'tampered.pt'), '--out-dir', str(tmp_path/'tampered')]))


class _PriorSession:
    def __init__(self, allowed):
        self.allowed = allowed
        self.env = type('Env', (), {'cursor': 0, 'episode': {'datasets': ['gsm8k']}})()

    def mask(self):
        return self.allowed.clone()


def test_runner_up_keeps_second_prior_even_when_its_prediction_is_lower():
    from wmsched_llm.multinode.routing import quality_action_mask
    data, config, session, forecast = case()
    config['quality_guard_scope'] = 'runner_up'
    forecast['quality_prob'] = torch.tensor([.1, .9, 0.])
    mask, audit = quality_action_mask(session, data, forecast, config)
    assert mask.tolist() == [True, True, False]
    assert audit['quality_guard_reference_action'] == 1
    assert audit['quality_guard_runner_up_action'] == 0
    assert audit['quality_guard_scope'] == 'runner_up'
    legacy = dict(config, quality_guard_scope='predicted_dominance')
    assert quality_action_mask(session, data, forecast, legacy)[0].tolist() == [False, True, False]
    omitted = dict(config)
    del omitted['quality_guard_scope']
    assert quality_action_mask(session, data, forecast, omitted)[0].tolist() == [False, True, False]


def test_task_guarded_runner_up_preserves_gsm_quality_and_mbpp_choices():
    from wmsched_llm.multinode.routing import quality_action_mask, quality_guard_binding
    data = {'quality_baseline': {'gsm8k': [.4, .8, 0.], 'mbpp': [.4, .8, 0.]},
            'actions': [{'kind': 'dispatch'}, {'kind': 'dispatch'}, {'kind': 'reject'}],
            'contract_hash': 'test'}
    config = dict(quality_guard=True, quality_guard_scope='task_guarded_runner_up')
    forecast = dict(quality_prob=torch.tensor([.6, .9, 0.]))
    session = _PriorSession(torch.tensor([True, True, False]))
    gsm, audit = quality_action_mask(session, data, forecast, config)
    assert gsm.tolist() == [False, True, False]
    assert audit['quality_guard_scope'] == 'task_guarded_runner_up'
    forecast['quality_prob'][0] = .95
    assert quality_action_mask(session, data, forecast, config)[0].tolist() == [True, True, False]
    forecast['quality_prob'][0] = .6
    session.env.episode['datasets'] = ['mbpp']
    assert quality_action_mask(session, data, forecast, config)[0].tolist() == [True, True, False]
    session.allowed[0] = False
    assert quality_action_mask(session, data, forecast, config)[0].tolist() == [False, True, False]
    binding = quality_guard_binding(config, data)
    assert binding['quality_guard_scope'] == 'task_guarded_runner_up'
    assert binding['quality_guard_protocol'] != quality_guard_binding(
        dict(config, quality_guard_scope='runner_up'), data)['quality_guard_protocol']


def test_predicted_runner_up_blocks_a_lower_prediction_without_reading_labels():
    from wmsched_llm.multinode.routing import quality_action_mask, quality_guard_binding
    data = {'quality_baseline': {'mbpp': [.37, .55, .69, .72, 0.]},
            'actions': [{'kind': 'dispatch'}]*4+[{'kind': 'reject'}],
            'contract_hash': 'test', 'quality': torch.tensor([1., 1., 1., 0., 0.])}
    config = dict(quality_guard=True, quality_guard_scope='predicted_runner_up')
    session = _PriorSession(torch.tensor([True, True, True, True, False]))
    session.env.episode['datasets'] = ['mbpp']
    lower = dict(quality_prob=torch.tensor([.99, .99, .90, .97, 0.]))
    mask, audit = quality_action_mask(session, data, lower, config)
    assert mask.tolist() == [False, False, False, True, False]
    assert audit['quality_guard_reference_action'] == 3
    assert audit['quality_guard_runner_up_action'] == 2
    supported = dict(quality_prob=torch.tensor([.2, .2, .98, .97, 0.]))
    assert quality_action_mask(session, data, supported, config)[0].tolist() == [False, False, True, True, False]
    data['quality'] = 1-data['quality']
    assert quality_action_mask(session, data, lower, config)[0].tolist() == mask.tolist()
    binding = quality_guard_binding(config, data)
    assert binding['quality_guard_scope'] == 'predicted_runner_up'
    assert binding['quality_guard_protocol'] != quality_guard_binding(
        dict(config, quality_guard_scope='runner_up'), data)['quality_guard_protocol']


def test_runner_up_excludes_lower_priors_and_an_unauthorized_runner_up():
    from wmsched_llm.multinode.routing import quality_action_mask, second_dispatch_index
    assert second_dispatch_index(torch.tensor([.37, .55, .69, .72, 0.])) == 2
    assert second_dispatch_index(torch.tensor([.1, .4, .9, .2, 0.])) == 1
    assert second_dispatch_index(torch.tensor([.2, .8, .8, .1, 0.])) == 2
    assert second_dispatch_index(torch.tensor([.2, .3, .4, .5, 1.])) == 2
    data = {'quality_baseline': {'gsm8k': [.37, .55, .69, .72, 0.]}}
    config = dict(quality_guard=True, quality_guard_scope='runner_up')
    forecast = dict(quality_prob=torch.tensor([.99, .99, .01, .40, 0.]))
    public, _ = quality_action_mask(_PriorSession(torch.tensor([True, True, True, True, False])), data, forecast, config)
    assert public.tolist() == [False, False, True, True, False]
    blocked, audit = quality_action_mask(_PriorSession(torch.tensor([True, True, False, True, False])), data, forecast, config)
    assert blocked.tolist() == [False, False, False, True, False]
    assert audit['quality_guard_reference_action'] == 3
    assert audit['quality_guard_runner_up_action'] == 2
    trusted, _ = quality_action_mask(_PriorSession(torch.tensor([True, True, True, False, False])), data, forecast, config)
    assert trusted.tolist() == [False, False, True, False, False]
    changed = dict(data, quality=torch.zeros(5))
    again, _ = quality_action_mask(_PriorSession(torch.tensor([True, True, True, True, False])), changed, forecast, config)
    assert again.tolist() == public.tolist()


def test_private_reference_already_at_runner_up_does_not_add_another_model():
    from wmsched_llm.multinode.routing import quality_action_mask
    data, config, session, forecast = case()
    config['quality_guard_scope'] = 'runner_up'
    forecast['quality_prob'] = torch.tensor([.1, .99, 0.])
    ep = copy.deepcopy(session.env.episode)
    ep['private_requests'] = [True]*len(ep['datasets'])
    data['config']['trusted_node_ids'] = [data['nodes'][0]['id']]
    private = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    mask, audit = quality_action_mask(private, data, forecast, config)
    assert mask.tolist() == [True, False, False]
    assert audit['quality_guard_reference_action'] == 0
    assert audit['quality_guard_runner_up_action'] == 0


def test_unknown_guard_scope_is_rejected_before_training():
    from pathlib import Path
    from wmsched_llm.multinode.routing import _validate_config, quality_action_mask
    data, config, session, forecast = case()
    config['quality_guard_scope'] = 'open_smaller_models'
    with pytest.raises(ValueError, match='quality_guard_scope'):
        quality_action_mask(session, data, forecast, config)
    root = Path(__file__).resolve().parents[1]
    full = yaml.safe_load((root/'configs'/'multinode_routing_quality_guard.yaml').read_text(encoding='utf-8'))
    episodes = {'episodes': {'train': list(range(full['episodes_per_epoch']))}}
    _validate_config(full, episodes)
    full['quality_guard_scope'] = 'runner_up'
    _validate_config(full, episodes)
    full['quality_guard_scope'] = 'open_smaller_models'
    with pytest.raises(ValueError, match='quality_guard_scope'):
        _validate_config(full, episodes)


def test_runner_up_binding_does_not_change_the_default_guard_binding():
    from wmsched_llm.multinode.routing import (QUALITY_GUARD_PROTOCOL, RUNNER_UP_GUARD_PROTOCOL,
                                               quality_guard_binding)
    data, config, _, _ = case()
    default = quality_guard_binding(config, data)
    assert default['quality_guard_protocol'] == QUALITY_GUARD_PROTOCOL
    assert 'quality_guard_scope' not in default
    widened = quality_guard_binding(dict(config, quality_guard_scope='runner_up'), data)
    assert widened['quality_guard_protocol'] == RUNNER_UP_GUARD_PROTOCOL
    assert widened['quality_guard_scope'] == 'runner_up'
    assert widened['quality_guard_reference_sha256'] == default['quality_guard_reference_sha256']
    assert quality_guard_binding(dict(config, quality_guard=False), data) == {}


def test_runner_up_exploration_cannot_leave_the_mask_or_read_gold():
    from wmsched_llm.multinode.routing import rollout, routing_metrics
    data, norm, router, _ = setup()
    ep = copy.deepcopy(data['episodes']['train'][0])
    ep['private_requests'] = [False]*len(ep['datasets'])
    ep['allowed_nodes'] = [[n['id'] for n in data['nodes']] for _ in ep['datasets']]
    config = dict(quality_guard=True, quality_guard_scope='runner_up',
                  exploration_epsilon=.99, enable_probe=False)
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.2, .8, 0.]
    with torch.no_grad():
        for param in router.policy_net.parameters():
            param.zero_()
        router.policy_net[-1].bias[2] = 100.
    rows, batch = rollout(router, data, [ep], None, norm, config, method='analytic',
                         sampling=True, seed=2026, enable_probe=False)
    assert batch['action_masks'].tolist() == [[1., 1., 0.]]*len(rows)
    assert set(batch['actions'].tolist()) <= {0, 1}
    assert all(row['quality_guard_reference_action'] == 1 for row in rows)
    assert all(row['quality_guard_runner_up_action'] == 0 for row in rows)
    altered = copy.deepcopy(ep)
    altered['quality'] = 1.-altered['quality']
    rows2, batch2 = rollout(router, data, [altered], None, norm, config, method='analytic',
                           sampling=True, seed=2026, enable_probe=False)
    assert torch.equal(batch['actions'], batch2['actions'])
    assert torch.equal(batch['states'], batch2['states'])
    assert torch.equal(batch['action_masks'], batch2['action_masks'])
    assert routing_metrics(rows)['quality_guard_prediction_violations'] == 0
    assert all(row['quality_guard_mask'][row['joint_action']] for row in rows2)


def test_single_action_guard_does_not_report_nonexistent_parameter_updates(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    for episodes in data['episodes'].values():
        for ep in episodes:
            ep['private_requests'] = [False]*len(ep['datasets'])
            ep['allowed_nodes'] = [[n['id'] for n in data['nodes']] for _ in ep['datasets']]
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.4, .8, 0.]
    torch.save(data, tmp_path/'data.pt')
    path = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg.update(method='analytic', quality_guard=True, epochs=1,
        warmstart_epochs=2, warmstart_learning_rate=.003, warmstart_batch_size=3)
    path.write_text(yaml.safe_dump(cfg))
    result = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert result['training_diagnostics']['optimizer_steps'] > 0
    assert result['training_diagnostics']['max_gradient_norm'] == 0.
    assert result['weights_updated'] is False


def test_runner_up_training_freezes_and_rejects_scope_tampering(tmp_path, predictor_case):
    import pandas as pd
    from wmsched_llm.multinode.routing import RUNNER_UP_GUARD_PROTOCOL, run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    for episodes in data['episodes'].values():
        for ep in episodes:
            ep['private_requests'] = [False]*len(ep['datasets'])
            ep['allowed_nodes'] = [[n['id'] for n in data['nodes']] for _ in ep['datasets']]
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.4, .8, 0.]
    torch.save(data, tmp_path/'data.pt')
    path = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg.update(method='analytic', quality_guard=True, quality_guard_scope='runner_up', epochs=1,
        warmstart_epochs=2, warmstart_learning_rate=.003, warmstart_batch_size=3)
    path.write_text(yaml.safe_dump(cfg))
    trained = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert trained['binding']['quality_guard_protocol'] == RUNNER_UP_GUARD_PROTOCOL
    assert trained['binding']['quality_guard_scope'] == 'runner_up'
    decisions = pd.read_parquet(tmp_path/'trained/validation_decisions.parquet')
    assert set(decisions['quality_guard_reference_action']) == {1}
    assert set(decisions['quality_guard_runner_up_action']) == {0}
    assert all(list(mask)[:2] == [True, True] for mask in decisions['quality_guard_mask'])
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    for key, value in trained['validation'].items():
        if key != 'mean_decision_compute_ms':
            assert frozen['validation'][key] == value
    assert frozen['weights_updated'] is False
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    saved['config']['quality_guard_scope'] = 'predicted_dominance'
    torch.save(saved, tmp_path/'tampered.pt')
    with pytest.raises(ValueError, match='binding'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'tampered.pt'), '--out-dir', str(tmp_path/'tampered')]))
