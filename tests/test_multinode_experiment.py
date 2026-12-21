import json

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments


def test_one_command_runs_main_initialization_and_frozen_checks(tmp_path, predictor_case, capsys):
    from wmsched_llm.multinode.experiment import build_parser, run
    common, _ = arguments(tmp_path, predictor_case)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(latency_risk=True, quality_constraint=True, quality_evaluation_reference='same_stream',
               credit_assignment='return_to_go',
               warmstart_epochs=2, warmstart_learning_rate=.003, warmstart_batch_size=3)
    config.write_text(yaml.safe_dump(cfg))
    report = run(build_parser().parse_args(common+['--epochs', '1', '--with-no-risk',
        '--out-dir', str(tmp_path/'experiment')]))
    log=capsys.readouterr().out
    for stage in ('train','frozen_best','frozen_initialization','complete'):
        assert 'stage='+stage+' arm=risk_quality' in log
    assert set(report['arms']) == {'risk_quality', 'no_risk_quality'}
    for arm in report['arms'].values():
        assert arm['frozen_decisions_match']
        assert arm['initialization_metrics_match']
        assert isinstance(arm['quality_qualified'], bool)
        assert arm['evaluation_reference']['selection_split'] == 'train'
    assert json.loads((tmp_path/'experiment/summary.json').read_text()) == report
    saved = torch.load(tmp_path/'experiment/risk_quality/best.pt', weights_only=True)
    saved['config']['credit_assignment'] = 'trajectory'
    torch.save(saved, tmp_path/'changed_credit.pt')
    from wmsched_llm.multinode.routing import build_parser as router_parser, run as router_run
    with pytest.raises(ValueError, match='binding'):
        router_run(router_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'changed_credit.pt'), '--out-dir', str(tmp_path/'invalid_credit')]))
    with pytest.raises(FileExistsError):
        run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'experiment')]))


def test_gpu_entry_rejects_the_obsolete_absolute_floor_preset(tmp_path, predictor_case):
    from wmsched_llm.multinode.experiment import build_parser, run
    common, _ = arguments(tmp_path, predictor_case)
    with pytest.raises(ValueError, match='same_stream'):
        run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'rejected')]))


def test_teacher_score_prior_entry_runs_frozen_and_initialization_checks(tmp_path, predictor_case):
    from wmsched_llm.multinode.experiment import build_parser, run
    common, _ = arguments(tmp_path, predictor_case)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(latency_risk=True, quality_constraint=True, quality_evaluation_reference='same_stream',
               quality_training_reference='same_stream', credit_assignment='return_to_go',
               warmstart_epochs=0, teacher_score_prior=True, warmstart_teacher='quality_constrained',
               teacher_quality_source='world_model', teacher_quality_calibration_rounds=8)
    config.write_text(yaml.safe_dump(cfg))
    report = run(build_parser().parse_args(common+['--epochs', '1',
        '--out-dir', str(tmp_path/'teacher_prior_experiment')]))
    arm = report['arms']['risk_quality']
    assert arm['frozen_decisions_match']
    assert arm['initialization_metrics_match']
    saved = torch.load(tmp_path/'teacher_prior_experiment/risk_quality/best.pt', weights_only=True)
    assert saved['initialization']['behavior_cloning'] is False


def test_experiment_pins_predictor_across_all_arms(tmp_path, predictor_case, monkeypatch):
    from wmsched_llm.multinode import experiment
    common, predictor = arguments(tmp_path, predictor_case)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(latency_risk=True, quality_constraint=True, quality_evaluation_reference='same_stream',
               warmstart_epochs=1, warmstart_learning_rate=.003, warmstart_batch_size=3)
    config.write_text(yaml.safe_dump(cfg))
    original_run = experiment.routing.run
    def replace_after_checks(args):
        result = original_run(args)
        if str(args.out_dir).endswith('risk_quality_initialization_frozen'):
            saved = torch.load(predictor, weights_only=True)
            saved['config']['audit_marker'] = 'replacement between matched arms'
            torch.save(saved, predictor)
        return result
    monkeypatch.setattr(experiment.routing, 'run', replace_after_checks)
    with pytest.raises(RuntimeError, match='inputs|predictor'):
        experiment.run(experiment.build_parser().parse_args(common+['--epochs', '1', '--with-no-risk',
            '--out-dir', str(tmp_path/'experiment')]))
