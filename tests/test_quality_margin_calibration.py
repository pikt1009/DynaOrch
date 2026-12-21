import copy

import pandas as pd
import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments
from tests.test_quality_action_guard import _PriorSession


def test_margin_guard_keeps_any_qualified_authorized_model_and_binds_margin():
    from wmsched_llm.multinode.routing import quality_action_mask, quality_guard_binding
    data = dict(quality_baseline={'gsm8k': [.4, .6, .8, .9, 0.]},
                actions=[{'kind': 'dispatch'}]*4+[{'kind': 'reject'}], contract_hash='test')
    cfg = dict(quality_guard=True, quality_guard_scope='predicted_margin',
               quality_guard_margins={'gsm8k': .01})
    forecast = dict(quality_prob=torch.tensor([.995, .999, .2, .999, 0.]))
    session = _PriorSession(torch.tensor([True, False, True, True, False]))
    mask, audit = quality_action_mask(session, data, forecast, cfg)
    assert mask.tolist() == [True, False, False, True, False]
    assert audit['quality_guard_reference_action'] == 3
    assert audit['quality_guard_margin'] == .01
    changed = dict(cfg, quality_guard_margins={'gsm8k': 0.})
    assert quality_guard_binding(cfg, data) != quality_guard_binding(changed, data)
    for value in (-.01, float('nan'), True, 1.01):
        with pytest.raises(ValueError, match='margin'):
            quality_action_mask(session, data, forecast,
                                dict(cfg, quality_guard_margins={'gsm8k': value}))


def test_guard_report_exposes_singleton_action_support():
    from wmsched_llm.multinode.routing import routing_metrics, _control_rows
    from tests.test_quality_action_guard import case
    data, config, _, _ = case()
    rows = _control_rows(data, data['episodes']['train'], config)
    report = routing_metrics(rows)
    assert report['quality_guard_singleton_requests'] == sum(
        sum(row['quality_guard_mask']) == 1 for row in rows)
    assert report['quality_guard_mean_allowed_actions'] == pytest.approx(
        sum(sum(row['quality_guard_mask']) for row in rows)/len(rows))


def configure(tmp_path, predictor_case):
    common, predictor = arguments(tmp_path, predictor_case)
    path = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg.update(latency_risk=True, quality_constraint=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', warmstart_teacher='quality_constrained',
        teacher_quality_source='world_model', teacher_score_prior=True, warmstart_epochs=0,
        teacher_quality_calibration_rounds=3, epochs=1, quality_guard=True,
        quality_guard_scope='predicted_margin',
        quality_guard_margins={task: 0. for task in predictor_case[0]['quality_baseline']},
        quality_guard_calibration_margins=[0., .01, .05], matched_guard_controls=True)
    path.write_text(yaml.safe_dump(cfg))
    return common, predictor, cfg


def test_margin_calibration_never_reads_validation_and_matches_frozen_actor(tmp_path, predictor_case):
    from wmsched_llm.multinode import routing as r
    common, predictor, cfg = configure(tmp_path, predictor_case)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    model = r._bundle(data, r.sha256(tmp_path/'data.pt'), predictor, 'cpu', 'rssm')
    risks = dict(current=r.fit_latency_risk(data, model), analytic=r.fit_latency_risk(data))
    first = r.calibrate_quality_teacher(data, cfg, risk_models=risks, predictor_bundle=model)
    altered = copy.deepcopy(data)
    for ep in altered['episodes']['validation']:
        ep['quality'] = 1-ep['quality']
        ep['inference_s'] = torch.ones_like(ep['inference_s'])*1000
    second = r.calibrate_quality_teacher(altered, cfg, risk_models=risks, predictor_bundle=model)
    assert first == second
    assert first['guard_calibration']['selection_split'] == 'train'
    assert first['training_quality']['satisfied']
    report = r.run(r.build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    state = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    assert state['config']['quality_guard_margins'] == first['quality_guard_margins']
    assert report['warmstart_training_quality']['satisfied']
    assert report['matched_controls']['analytic_score_matched_guard']['quality_constraint']['protocol'] == 'per_task_quality_lagrangian_v1'
    frozen = r.run(r.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert report['quality_constraint'] == frozen['quality_constraint']
    for key, value in report['validation'].items():
        if key != 'mean_decision_compute_ms':
            assert frozen['validation'][key] == value
    for name in report['matched_controls']:
        assert report['matched_controls'][name]['quality_constraint'] == frozen['matched_controls'][name]['quality_constraint']
        records = pd.read_parquet(tmp_path/'trained'/(name+'_decisions.parquet'))
        assert records.authorization_violation.sum() == 0
        assert all(mask[action] for mask, action in zip(records.quality_guard_mask, records.joint_action))
    state['config']['quality_guard_margins']['gsm8k'] += .01
    torch.save(state, tmp_path/'tampered.pt')
    with pytest.raises(ValueError, match='binding|margin|calibration'):
        r.run(r.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'tampered.pt'), '--out-dir', str(tmp_path/'tampered')]))


def test_matched_controls_reject_an_uncalibrated_teacher(tmp_path, predictor_case):
    from wmsched_llm.multinode import routing as r
    common, _, cfg = configure(tmp_path, predictor_case)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    cfg.pop('quality_guard_calibration_margins')
    cfg.update(warmstart_teacher='analytic', teacher_score_prior=False)
    with pytest.raises(ValueError, match='calibrated|conditional|teacher'):
        r._validate_config(cfg, data)
    with pytest.raises(ValueError, match='calibrated|conditional|teacher'):
        r.matched_guard_rollouts(data, data['episodes']['validation'], cfg, None, None, None)


def test_failed_margin_calibration_retains_candidate_shortfalls(tmp_path, predictor_case):
    from wmsched_llm.multinode import routing as r
    _, predictor, cfg = configure(tmp_path, predictor_case)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    model = r._bundle(data, r.sha256(tmp_path/'data.pt'), predictor, 'cpu', 'rssm')
    cfg.update(teacher_quality_calibration_rounds=1)
    reference = r.fit_quality_reference(data)
    reference['targets'] = {task: 1. for task in reference['targets']}
    result = r.calibrate_quality_teacher(data, cfg, reference=reference, predictor_bundle=model,
        risk_models=dict(analytic=r.fit_latency_risk(data), current=r.fit_latency_risk(data, model)))
    assert not result['training_quality']['satisfied']
    assert result['guard_calibration']['feasible_candidate_found'] is False
    assert len(result['guard_calibration']['candidates']) == 3
    assert all(not trial['training_quality']['satisfied']
               for trial in result['guard_calibration']['candidates'])


def test_existing_checkpoint_can_add_matched_controls_without_retraining(tmp_path, predictor_case):
    from wmsched_llm.multinode import routing as r
    common, _, cfg = configure(tmp_path, predictor_case)
    cfg.pop('quality_guard_calibration_margins')
    cfg.update(quality_guard_scope='predicted_runner_up', matched_guard_controls=False)
    (tmp_path/'routing.yaml').write_text(yaml.safe_dump(cfg))
    trained = r.run(r.build_parser().parse_args(common+['--out-dir', str(tmp_path/'old_run')]))
    path = tmp_path/'old_run/best.pt'
    previous_hash = r.sha256(path)
    frozen = r.run(r.build_parser().parse_args(common+['--evaluate-only', '--with-matched-controls',
        '--checkpoint', str(path), '--out-dir', str(tmp_path/'new_diagnostics')]))
    assert r.sha256(path) == previous_hash
    assert not frozen['weights_updated']
    assert frozen['binding'] == trained['binding']
    assert set(frozen['matched_controls']) == {'teacher_matched_guard', 'analytic_score_matched_guard'}
    for key, value in trained['validation'].items():
        if key != 'mean_decision_compute_ms':
            assert frozen['validation'][key] == value
