import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_matched_predictors import sources
from tests.test_multinode_predictor import predictor_case


def base_config():
    return dict(seed=2026, cpu_threads=1, epochs=1, episodes_per_epoch=1,
        group_size=2, update_epochs=1, hidden_dim=8, learning_rate=.003,
        clip_ratio=.2, kl_coef=.01, exploration_epsilon=.1, patience=1,
        method='rssm', enable_probe=True, latency_risk=True, quality_constraint=True,
        quality_guard=True, quality_guard_scope='predicted_budget',
        quality_budget_fraction=1., quality_budget_calibration_fractions=[0., .5, 1.],
        matched_guard_controls=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', teacher_score_prior=True,
        warmstart_teacher='quality_constrained', warmstart_epochs=0,
        teacher_quality_source='world_model', teacher_quality_calibration_rounds=2)


@pytest.mark.parametrize('name,changes', [
    ('no_credit_spending', {'quality_budget_fraction': 0.,
                            'quality_budget_calibration_fractions': [0.]}),
    ('no_probe', {'enable_probe': False}),
    ('no_latency_risk', {'latency_risk': False}),
])
def test_ablation_changes_only_declared_keys(name, changes):
    from wmsched_llm.multinode.budget_ablations import ablation_config
    base = base_config()
    before = copy.deepcopy(base)
    actual = ablation_config(base, name)
    assert actual == dict(base, **changes)
    assert base == before
    actual['quality_budget_calibration_fractions'].append(.9)
    assert base == before


def test_invalid_base_or_control_fails_before_outputs(tmp_path):
    from wmsched_llm.multinode.budget_ablations import ablation_config, build_parser, run
    with pytest.raises(ValueError, match='Unknown'):
        ablation_config(base_config(), 'made_up')
    with pytest.raises(ValueError, match='base|complete'):
        ablation_config(dict(base_config(), latency_risk=False), 'no_probe')
    for switches in (['--seeds', '1', '1'], ['--seeds', '-1']):
        args = build_parser().parse_args(['--out-dir', str(tmp_path/'unused'), *switches])
        with pytest.raises(ValueError):
            run(args)
    assert not (tmp_path/'unused').exists()


@pytest.mark.parametrize('name', ['no_credit_spending', 'no_probe', 'no_latency_risk'])
def test_real_cpu_ablation_trains_once_and_frozen_rechecks(tmp_path, predictor_case, name):
    from wmsched_llm.multinode.budget_ablations import ablation_config, run_verified
    from wmsched_llm.world_model.replay import sha256
    data, dataset, donor, _ = sources(tmp_path, predictor_case)
    config = ablation_config(dict(base_config(), world_model_checkpoint=str(donor)), name)
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(config))
    before = {str(p): sha256(p) for p in (dataset, donor, path)}
    out = tmp_path/'arm'
    report = run_verified(path, dataset, 'cpu', 2026, out)
    assert report['frozen_decisions_match'] and report['initialization_metrics_match']
    assert report['quality_pass'] == report['quality_constraint']['satisfied']
    assert len(list(out.glob('*/training_history.csv'))) == 1
    saved = torch.load(out/'policy/best.pt', weights_only=True)
    assert saved['config']['quality_guard_scope'] == 'predicted_budget'
    assert saved['binding']['feature_protocol'].endswith('task_credit_and_count_log1p_v1')
    if name == 'no_credit_spending':
        assert saved['config']['quality_budget_fraction'] == 0.
        assert saved['config']['quality_budget_calibration_fractions'] == [0.]
        assert report['validation']['quality_budget_spending_requests'] == 0
    if name == 'no_probe':
        assert report['validation']['probe_attempts'] == 0
    if name == 'no_latency_risk':
        assert not saved['config']['latency_risk']
        assert 'latency_risk_state' not in saved
    assert all(sha256(p) == digest for p, digest in before.items())
    with pytest.raises(FileExistsError):
        run_verified(path, dataset, 'cpu', 2026, out)


def test_batch_retains_errors_quality_failures_and_all_seeds(tmp_path, monkeypatch):
    from wmsched_llm.multinode import budget_ablations as module
    config = tmp_path/'base.yaml'
    config.write_text(yaml.safe_dump(base_config()))
    data, donor = tmp_path/'data.pt', tmp_path/'donor.pt'
    data.write_bytes(b'dataset')
    donor.write_bytes(b'predictor')
    base = base_config()
    base['world_model_checkpoint'] = str(donor)
    config.write_text(yaml.safe_dump(base))
    references = [dict(method='rssm', seed=seed, status='reused_reference', quality_pass=True,
        joint=.5, mean_latency_s=2., p95_latency_s=3., probes=1) for seed in (2026,2027)]
    for row in references:
        folder=tmp_path/str(row['seed'])/'risk_quality'
        folder.mkdir(parents=True)
        (folder/'metrics.json').write_text('{}')
        (folder/'best.pt').write_bytes(b'reference')
        (folder.parent/'summary.json').write_text('{}')
        row['source_metrics']=str(folder/'metrics.json')
    monkeypatch.setattr(module, '_references', lambda *args, **kwargs: copy.deepcopy(references))
    def fake_run(path, dataset, device, seed, output):
        if seed == 2026:
            raise RuntimeError('retained failure')
        return dict(quality_pass=False, validation=dict(joint_satisfaction_rate=.4,
            mean_latency_s=2., p95_latency_s=3., successful_probes=0),
            quality_constraint=dict(satisfied=False, per_task={'mbpp': {'satisfied':False}}),
            binding={}, frozen_decisions_match=True, initialization_metrics_match=True,
            source_metrics=str(output/'policy/metrics.json'))
    monkeypatch.setattr(module, 'run_verified', fake_run)
    args = module.build_parser().parse_args(['--config',str(config),'--dataset',str(data),
        '--device','cpu','--seeds','2026','2027','--out-dir',str(tmp_path/'batch')])
    report = module.run(args)
    assert len(report['results']) == 8
    actual = [r for r in report['results'] if r['method'] != 'rssm']
    assert [r['status'] for r in actual].count('error') == 3
    assert [r['status'] for r in actual].count('quality_failed') == 3
    assert not report['all_qualified']
    assert (tmp_path/'batch/summary.csv').is_file()
    assert json.loads((tmp_path/'batch/summary.json').read_text())['results'] == report['results']
    with pytest.raises(FileExistsError):
        module.run(args)


def test_missing_reference_stops_before_new_training(tmp_path, monkeypatch):
    from wmsched_llm.multinode import budget_ablations as module
    config = tmp_path/'base.yaml'
    config.write_text(yaml.safe_dump(dict(base_config(),world_model_checkpoint=str(tmp_path/'donor'))))
    (tmp_path/'donor').write_bytes(b'donor')
    (tmp_path/'data').write_bytes(b'data')
    monkeypatch.setattr(module, '_references', lambda *args, **kwargs: [])
    monkeypatch.setattr(module, 'run_verified', lambda *a, **k: pytest.fail('training must not start'))
    args=module.build_parser().parse_args(['--config',str(config),'--dataset',str(tmp_path/'data'),
        '--device','cpu','--out-dir',str(tmp_path/'out')])
    with pytest.raises(ValueError, match='reference'):
        module.run(args)
    assert not (tmp_path/'out').exists()


def test_partial_batch_is_not_reported_as_complete_or_qualified(tmp_path):
    from wmsched_llm.multinode.budget_ablations import _save
    report=dict(expected_job_count=9,results=[dict(method='rssm',seed=2026,
        status='reused_reference',quality_pass=True,joint=.5,mean_latency_s=2.,p95_latency_s=3.)])
    _save(tmp_path,report)
    assert not report['complete'] and not report['all_qualified']
    assert report['finished_job_count']==0


def test_frozen_best_mismatch_is_not_silently_accepted(tmp_path,predictor_case,monkeypatch):
    from wmsched_llm.multinode import budget_ablations as module
    _,dataset,donor,_=sources(tmp_path,predictor_case)
    config=module.ablation_config(dict(base_config(),world_model_checkpoint=str(donor)),'no_probe')
    path=tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(config))
    original=module.routing.run
    def tampered(args):
        report=original(args)
        if args.evaluate_only:
            report['validation']['joint_satisfaction_rate']+=.1
        return report
    monkeypatch.setattr(module.routing,'run',tampered)
    with pytest.raises(RuntimeError,match='Frozen metric mismatch'):
        module.run_verified(path,dataset,'cpu',2026,tmp_path/'tampered')


def write_reference(root,base,*,fraction,flat=False):
    from wmsched_llm.multinode.session import digest
    folder=(root/'predicted_runner_up_cuda_fixture' if flat else
            root/'guarded_seed2026_budget_fixture'/'risk_quality')
    folder.mkdir(parents=True)
    teacher=dict(quality_budget_fraction=fraction,training_quality={'satisfied':True},
        guard_calibration=dict(protocol='train_only_predicted_quality_budget_search_v1',
            selection_split='train',feasible_candidate_found=True,
            candidates=[{'fraction':v} for v in base['quality_budget_calibration_fractions']]))
    binding=dict(dataset_sha256='data',world_model_sha256='quality',
        quality_guard_scope='predicted_budget',quality_budget_fraction=fraction,
        quality_teacher_state_sha256=digest(teacher))
    state=dict(config=dict(base,quality_budget_fraction=fraction),binding=binding,
               teacher_quality_calibration=teacher)
    torch.save(state,folder/'best.pt')
    metrics=dict(binding=binding,method='rssm',mode='routing_training',
        validation=dict(joint_satisfaction_rate=.5,mean_latency_s=2.,p95_latency_s=3.,successful_probes=1),
        quality_constraint=dict(satisfied=True,per_task={'mbpp':{'satisfied':True}}))
    (folder/'metrics.json').write_text(json.dumps(metrics))
    if not flat:
        summary=dict(protocol='same_stream_quality_grpo_experiment_v1',world_model_sha256='quality',
            arms=dict(risk_quality=dict(validation=metrics['validation'],quality_qualified=True,
                per_task_quality=metrics['quality_constraint']['per_task'],
                frozen_decisions_match=True,initialization_metrics_match=True)))
        (folder.parent/'summary.json').write_text(json.dumps(summary))
    return folder


def test_reference_accepts_train_selected_fraction_and_rejects_false_calibration(tmp_path):
    from wmsched_llm.multinode.budget_ablations import _references
    base=base_config()
    folder=write_reference(tmp_path,base,fraction=.5)
    assert len(_references(tmp_path,base,[2026],'data','quality'))==1
    state=torch.load(folder/'best.pt',weights_only=True)
    state['teacher_quality_calibration']['guard_calibration']['selection_split']='validation'
    torch.save(state,folder/'best.pt')
    assert _references(tmp_path,base,[2026],'data','quality')==[]


def test_flat_legacy_reference_without_experiment_checks_is_not_reused(tmp_path):
    from wmsched_llm.multinode.budget_ablations import _references
    base=base_config()
    write_reference(tmp_path,base,fraction=1.,flat=True)
    assert _references(tmp_path,base,[2026],'data','quality')==[]


def test_reference_changed_in_last_job_cannot_publish_qualified_summary(tmp_path,monkeypatch):
    from wmsched_llm.multinode import budget_ablations as module
    root=tmp_path/'guarded_seed2026_budget_fixture'/'risk_quality'
    root.mkdir(parents=True)
    (root/'best.pt').write_bytes(b'checkpoint')
    (root/'metrics.json').write_text('{}')
    (root.parent/'summary.json').write_text('{}')
    (tmp_path/'data').write_bytes(b'data')
    (tmp_path/'donor').write_bytes(b'predictor')
    cfg=tmp_path/'base.yaml'
    cfg.write_text(yaml.safe_dump(dict(base_config(),world_model_checkpoint=str(tmp_path/'donor'))))
    monkeypatch.setattr(module,'_references',lambda *a,**k:[dict(method='rssm',seed=2026,
        quality_pass=True,status='reused_reference',joint=.5,mean_latency_s=2.,p95_latency_s=3.,
        source_metrics=str(root/'metrics.json'))])
    def last_job(*args):
        (root/'best.pt').write_bytes(b'changed while the last arm ran')
        return dict(quality_pass=True,validation=dict(joint_satisfaction_rate=.5,mean_latency_s=2.,
            p95_latency_s=3.,successful_probes=0),quality_constraint=dict(per_task={}),
            frozen_decisions_match=True,initialization_metrics_match=True,source_metrics='fixture')
    monkeypatch.setattr(module,'run_verified',last_job)
    args=module.build_parser().parse_args(['--config',str(cfg),'--dataset',str(tmp_path/'data'),
        '--device','cpu','--seeds','2026','--controls','no_probe','--out-dir',str(tmp_path/'batch')])
    with pytest.raises(RuntimeError,match='source changed'):
        module.run(args)
    report=json.loads((tmp_path/'batch/summary.json').read_text())
    assert not report['all_qualified'] and not report['complete']
    assert report['integrity_ok'] is False
