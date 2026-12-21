import json

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize('training_protocol,uncertain,risk', [('legacy', False, False),
    ('physical_reconstruction_v1', False, False), ('physical_reconstruction_v1', True, False),
    ('physical_reconstruction_v1', True, True)])
def test_multistep_cpu_train_freeze_and_binding(predictor_case, tmp_path, training_protocol, uncertain, risk):
    from wmsched_llm.multinode.multistep import build_parser, run
    from wmsched_llm.world_model.replay import sha256
    data, _, _, predictor_path = predictor_case
    dataset = tmp_path/'replay.pt'
    torch.save(data, dataset)
    saved = torch.load(predictor_path, weights_only=True)
    saved['binding']['dataset_sha256'] = sha256(dataset)
    torch.save(saved, predictor_path)
    cfg = dict(seed=2026, cpu_threads=1, history=3, horizon=4, hidden=8, latent=3,
        beam_width=2, epochs=2, batch_size=4, learning_rate=.001, patience=2, beta=.001,
        enable_probe=False, future_authorization='training_pattern_prior',
        world_model_checkpoint=str(predictor_path), dataset_sha256=sha256(dataset))
    if training_protocol != 'legacy':
        cfg.update(training_protocol=training_protocol, reconstruction_weight=1.)
    config = tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    base = ['--config', str(config), '--dataset', str(dataset), '--device', 'cpu']
    if uncertain:
        base.append('--interval-uncertainty')
    if risk:
        base.extend(['--latency-risk', '--quality-guard'])
    first = run(build_parser().parse_args(base+['--out-dir', str(tmp_path/'trained')]))
    second = run(build_parser().parse_args(base+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert first['protocol'] == second['protocol'] == 'multinode_load_planning_v2'
    assert not second['weights_updated']
    for method in first['routing']:
        for metric in ('quality_success_rate', 'joint_satisfaction_rate', 'p95_latency_s'):
            assert first['routing'][method]['validation'][metric] == second['routing'][method]['validation'][metric]
    expected = {'rssm_h1', 'rssm_h4', 'mlp_h4', 'rssm_reset_h4', 'analytic_h1', 'analytic_mean_h4'}
    if uncertain:
        expected = {name.replace('_h4', '_interval_h4') for name in expected}
        assert second['evaluation_policy']['interval_uncertainty'] == 'training_ratio_two_atom_mean_preserving_v1'
        assert len(second['evaluation_policy']['interval_laws']) == 4
    if risk:
        expected = {name.replace('_h1', '_risk_h1').replace('_h4', '_risk_h4') for name in expected}
        expected = {name.replace('_h4', '_guarded_h4') for name in expected}
        assert second['evaluation_policy']['latency_risk'] == 'train_task_action_latency_residual_ecdf_v1'
        assert second['evaluation_policy']['guard_protocol'] == 'H1_quality_and_ecdf_joint_preservation_v1'
        assert set(second['evaluation_policy']['latency_risk_state']) == {'analytic', 'shared_current_rssm'}
    assert expected == set(first['routing'])
    assert first['parameter_counts']['rssm'] == first['parameter_counts']['rssm_reset']
    assert abs(first['parameter_counts']['mlp']/first['parameter_counts']['rssm']-1) < .05
    assert all(v['validation']['authorization_violations'] == 0 for v in first['routing'].values())
    assert json.loads((tmp_path/'frozen/metrics.json').read_text())['weights_updated'] is False
    changed_config = tmp_path/'different.yaml'
    changed_config.write_text(yaml.safe_dump(dict(cfg, hidden=cfg['hidden']+1)))
    with pytest.raises(ValueError, match='config|architecture|binding'):
        run(build_parser().parse_args(['--config', str(changed_config), '--dataset', str(dataset),
            '--evaluate-only', '--checkpoint', str(tmp_path/'trained/best.pt'),
            '--out-dir', str(tmp_path/'different_architecture')]))
    altered = torch.load(dataset, weights_only=True)
    altered['episodes']['validation'][0]['quality'].zero_()
    torch.save(altered, dataset)
    with pytest.raises(ValueError, match='hash|binding'):
        run(build_parser().parse_args(base+['--evaluate-only', '--checkpoint',
            str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'bad')]))


def test_config_rejects_nonpositive_or_silently_changed_horizon(tmp_path):
    from wmsched_llm.multinode.multistep import validate_config
    cfg = dict(seed=2026, cpu_threads=1, history=8, horizon=0, hidden=32, latent=8,
        beam_width=4, epochs=2, batch_size=128, learning_rate=.001, patience=8, beta=.001,
        enable_probe=True)
    with pytest.raises(ValueError, match='horizon'):
        validate_config(cfg)
