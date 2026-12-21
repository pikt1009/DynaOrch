import copy

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_semantic_quality import semantic_case


def sources(tmp_path, predictor_case):
    from wmsched_llm.multinode.residual import (
        ResidualForecaster, REQUEST_QUALITY_PROTOCOL, base_state_digest, base_predictor_digest,
        matched_mlp_width)
    from wmsched_llm.multinode.semantic import semantic_digest
    from wmsched_llm.world_model.replay import sha256
    data, _, _, path = predictor_case
    bank = semantic_case(data)
    dataset = tmp_path/'data.pt'
    torch.save(data, dataset)
    original = torch.load(path, weights_only=True)
    original['binding']['dataset_sha256'] = sha256(dataset)
    original['config'].update(hidden_dim=8, latent_dim=3, training_seed=2026,
        epochs=1, batch_size=2, learning_rate=.001, beta=.001,
        auxiliary_weight=.05, residual_scale_s=5., patience=1)
    donor = copy.deepcopy(original)
    donor['model_config'].update(quality_action_dim=len(data['actions']), quality_hidden_dim=4,
                                 quality_semantic_dim=3)
    model = ResidualForecaster(**donor['model_config'])
    model.load_state_dict(original['model'], strict=False)
    with torch.no_grad():
        model.request_quality.net[-1].weight.fill_(.1)
    donor['model'] = model.state_dict()
    donor['request_quality_semantics'] = bank
    donor['request_quality_training'] = dict(protocol=REQUEST_QUALITY_PROTOCOL,
        base_state_sha256=base_state_digest(donor['model']),
        base_predictor_sha256=base_predictor_digest(donor), semantic_sha256=semantic_digest(bank),
        refitted_on_all_train=True)
    donor_path = tmp_path/'donor.pt'
    torch.save(donor, donor_path)
    paths = {}
    for method in ('mlp_capacity', 'rssm_reset'):
        target = copy.deepcopy(original)
        if method == 'mlp_capacity':
            target['model_config'].update(kind='mlp', hidden_dim=matched_mlp_width(
                original['model_config']['feature_dim'], original['model_config']['feedback_dim'],
                hidden_dim=8, latent_dim=3))
            target['config']['capacity_match_mlp'] = True
        else:
            target['model_config']['history_mode'] = 'reset'
        target['model'] = ResidualForecaster(**target['model_config']).state_dict()
        paths[method] = tmp_path/(method+'.pt')
        torch.save(target, paths[method])
    return data, dataset, donor_path, paths


@pytest.mark.parametrize('method', ['mlp_capacity', 'rssm_reset'])
def test_shared_head_preserves_base_and_matches_semantic_quality(tmp_path, predictor_case, method):
    from wmsched_llm.multinode.matched_predictors import compose
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.residual import base_predictor_digest, pack_batch
    from wmsched_llm.world_model.replay import sha256
    data, dataset, donor, paths = sources(tmp_path, predictor_case)
    before = {p: sha256(p) for p in [dataset, donor, *paths.values()]}
    out = tmp_path/'composed'
    report = compose(dataset, donor, paths[method], out, method=method)
    saved = torch.load(out/'best.pt', weights_only=True)
    old = torch.load(paths[method], weights_only=True)
    source = torch.load(donor, weights_only=True)
    assert report['base_unchanged'] and report['quality_predictions_match']
    assert base_predictor_digest(saved) == base_predictor_digest(old)
    for name, value in old['model'].items():
        assert torch.equal(saved['model'][name], value)
    for name, value in source['model'].items():
        if name.startswith('request_quality.'):
            assert torch.equal(saved['model'][name], value)
    loaded = FrozenNodePredictor(data, sha256(dataset), out/'best.pt')
    original = FrozenNodePredictor(data, sha256(dataset), paths[method])
    batch = pack_batch(data, 'train')
    assert torch.equal(loaded.model(batch, loaded.normalization, latency_only=True)['latency_s'],
                       original.model(batch, original.normalization, latency_only=True)['latency_s'])
    assert saved['shared_quality_transfer']['quality_source_sha256'] == sha256(donor)
    assert before == {p: sha256(p) for p in before}
    with pytest.raises(FileExistsError):
        compose(dataset, donor, paths[method], out, method=method)


def test_composition_rejects_wrong_kind_budget_and_donor_integrity(tmp_path, predictor_case):
    from wmsched_llm.multinode.matched_predictors import compose
    _, dataset, donor, paths = sources(tmp_path, predictor_case)
    with pytest.raises(ValueError, match='kind|history|method'):
        compose(dataset, donor, paths['rssm_reset'], tmp_path/'wrong_kind', method='mlp_capacity')
    saved = torch.load(paths['mlp_capacity'], weights_only=True)
    saved['config']['training_seed'] = 2027
    torch.save(saved, tmp_path/'different_budget.pt')
    with pytest.raises(ValueError, match='budget|seed'):
        compose(dataset, donor, tmp_path/'different_budget.pt', tmp_path/'wrong_budget', method='mlp_capacity')
    saved['config']['training_seed'] = 2026
    saved['config'].pop('epochs')
    source_without_budget = torch.load(donor, weights_only=True)
    source_without_budget['config'].pop('epochs')
    torch.save(saved, tmp_path/'missing_budget.pt')
    torch.save(source_without_budget, tmp_path/'missing_donor_budget.pt')
    with pytest.raises(ValueError, match='budget|missing'):
        compose(dataset, tmp_path/'missing_donor_budget.pt', tmp_path/'missing_budget.pt',
                tmp_path/'no_budget', method='mlp_capacity')
    source = torch.load(donor, weights_only=True)
    source['request_quality_training']['base_state_sha256'] = 'invalid'
    torch.save(source, tmp_path/'invalid_donor.pt')
    with pytest.raises(ValueError, match='integrity|binding'):
        compose(dataset, tmp_path/'invalid_donor.pt', paths['mlp_capacity'], tmp_path/'wrong_donor', method='mlp_capacity')


def test_batch_keeps_quality_failures_and_frozen_checks(tmp_path, predictor_case, monkeypatch):
    from wmsched_llm.multinode.comparison import run, build_parser
    _, dataset, donor, paths = sources(tmp_path, predictor_case)
    cfg = dict(seed=2026, cpu_threads=1, epochs=1, episodes_per_epoch=1, group_size=2,
        update_epochs=1, hidden_dim=8, learning_rate=.003, clip_ratio=.2, kl_coef=.01,
        exploration_epsilon=.1, patience=1, method='rssm', enable_probe=False,
        world_model_checkpoint=str(donor), latency_risk=True, quality_constraint=True,
        quality_guard=True, quality_guard_scope='predicted_runner_up', matched_guard_controls=True,
        quality_evaluation_reference='same_stream', quality_training_reference='same_stream',
        teacher_score_prior=True, warmstart_teacher='quality_constrained', warmstart_epochs=0,
        teacher_quality_source='world_model', teacher_quality_calibration_rounds=2)
    config = tmp_path/'routing.yaml'
    config.write_text(yaml.safe_dump(cfg))
    args = build_parser().parse_args(['--config', str(config), '--dataset', str(dataset),
        '--quality-checkpoint', str(donor), '--mlp-checkpoint', str(paths['mlp_capacity']),
        '--reset-checkpoint', str(paths['rssm_reset']), '--seeds', '2026', '--device', 'cpu',
        '--reference-root', str(tmp_path/'no_previous_results'), '--out-dir', str(tmp_path/'batch')])
    result = run(args)
    assert len(result['results']) == 2
    assert {row['method'] for row in result['results']} == {'mlp_capacity', 'rssm_reset'}
    assert (tmp_path/'batch/summary.csv').is_file()
    for row in result['results']:
        assert row['status'] in ('completed', 'quality_failed'), row
        assert row['frozen_decisions_match'] and row['initialization_metrics_match']
        assert row['quality_pass'] == (row['status'] == 'completed')
    with pytest.raises(FileExistsError):
        run(args)
    from wmsched_llm.multinode import experiment
    def fail(_):
        raise RuntimeError('Deliberate experiment failure')
    monkeypatch.setattr(experiment, 'run', fail)
    args.out_dir = str(tmp_path/'failed_batch')
    failed = run(args)
    assert [row['status'] for row in failed['results']] == ['error', 'error']
    assert 'Deliberate experiment failure' in (tmp_path/'failed_batch/mlp_capacity_seed2026.log').read_text()


def test_batch_rejects_invalid_budget_and_seeds_before_io(tmp_path):
    from wmsched_llm.multinode.comparison import run, build_parser
    for flags in (['--epochs', '0'], ['--seeds', '-1'], ['--seeds', '1', '1']):
        args = build_parser().parse_args(['--device', 'cpu', '--out-dir', str(tmp_path/'new'), *flags])
        with pytest.raises(ValueError):
            run(args)


def test_reference_reuse_rejects_unrequested_config_overrides(tmp_path):
    import json
    from wmsched_llm.multinode.comparison import _references
    config = dict(seed=2026, method='rssm', enable_probe=True, epochs=20)
    binding = dict(dataset_sha256='data', world_model_sha256='quality')
    path = tmp_path/'guarded_seed2026_one/risk_quality'
    path.mkdir(parents=True)
    state = dict(config=dict(config, policy_temperature=10.), binding=binding)
    torch.save(state, path/'best.pt')
    metrics = dict(binding=binding, method='rssm', mode='routing_training',
        validation=dict(joint_satisfaction_rate=.4, mean_latency_s=2.,
                        p95_latency_s=3., successful_probes=1),
        quality_constraint=dict(satisfied=True))
    summary = dict(protocol='same_stream_quality_grpo_experiment_v1', world_model_sha256='quality',
        arms=dict(risk_quality=dict(validation=metrics['validation'],
            quality_qualified=True, frozen_decisions_match=True, initialization_metrics_match=True)))
    (path.parent/'summary.json').write_text(json.dumps(summary))
    (path/'metrics.json').write_text(json.dumps(metrics))
    assert _references(tmp_path, config, [2026], 'data', 'quality') == []
    state['config'] = config
    torch.save(state, path/'best.pt')
    assert len(_references(tmp_path, config, [2026], 'data', 'quality')) == 1
    (path.parent/'summary.json').unlink()
    assert _references(tmp_path, config, [2026], 'data', 'quality') == []
    diagnostics = []
    assert _references(tmp_path, config, [2026], 'data', 'quality', diagnostics=diagnostics) == []
    assert len(diagnostics) == 1
    (path.parent/'summary.json').write_text(json.dumps(dict(summary,
        arms=dict(risk_quality=dict(summary['arms']['risk_quality'], frozen_decisions_match=False)))))
    assert _references(tmp_path, config, [2026], 'data', 'quality') == []
