import copy

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case


def arguments(tmp_path, predictor_case):
    data, _, _, predictor = predictor_case
    from wmsched_llm.world_model.replay import sha256
    path = tmp_path/'data.pt'
    torch.save(data, path)
    saved = torch.load(predictor, weights_only=True)
    saved['binding']['dataset_sha256'] = sha256(path)
    torch.save(saved, predictor)
    cfg = dict(seed=2026, cpu_threads=1, epochs=2, episodes_per_epoch=1, group_size=4,
        update_epochs=2, hidden_dim=8, learning_rate=.003, clip_ratio=.2, kl_coef=.01,
        exploration_epsilon=.2, patience=2, method='rssm', enable_probe=False,
        world_model_checkpoint=str(predictor))
    conf = tmp_path/'routing.yaml'
    conf.write_text(yaml.safe_dump(cfg))
    return ['--config', str(conf), '--dataset', str(path), '--device', 'cpu'], predictor


def test_training_frozen_roundtrip_and_forecaster_stays_frozen(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    from wmsched_llm.world_model.replay import sha256
    common, predictor = arguments(tmp_path, predictor_case)
    original = sha256(predictor)
    result = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert result['training_diagnostics']['optimizer_steps'] > 0
    assert result['training_diagnostics']['max_gradient_norm'] > 0
    assert result['predictor_weights_updated'] is False
    assert sha256(predictor) == original
    assert result['validation']['authorization_violations'] == 0
    assert (tmp_path/'trained/validation_decisions.parquet').is_file()
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['weights_updated'] is False
    for key, value in result['validation'].items():
        if key != 'mean_decision_compute_ms':
            assert frozen['validation'][key] == value
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    saved['binding']['dataset_sha256'] = 'wrong'
    torch.save(saved, tmp_path/'wrong.pt')
    with pytest.raises(ValueError, match='binding|hash|contract'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'wrong.pt'), '--out-dir', str(tmp_path/'invalid')]))


@pytest.mark.parametrize('method', ['analytic', 'none'])
def test_analytic_controls_train_without_loading_any_predictor(tmp_path, predictor_case, method):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    conf = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(conf.read_text())
    cfg.update(method=method, world_model_checkpoint='does-not-exist.pt', epochs=1)
    conf.write_text(yaml.safe_dump(cfg))
    result = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert result['binding']['world_model_sha256'] is None
    assert result['method'] == method


def test_bad_overrides_and_changed_predictor_are_rejected(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    with pytest.raises(ValueError, match='epochs'):
        run(build_parser().parse_args(common+['--epochs', '0', '--out-dir', str(tmp_path/'invalid')]))
    with pytest.raises(ValueError, match='episodes'):
        run(build_parser().parse_args(common+['--episodes-per-epoch', '999', '--out-dir', str(tmp_path/'invalid2')]))
    with pytest.raises(ValueError, match='predictor|method|history'):
        run(build_parser().parse_args(common+['--method', 'rssm_reset', '--out-dir', str(tmp_path/'invalid3')]))


def test_cli_predictor_override_is_restored_after_relocating_artifacts(tmp_path, predictor_case):
    import shutil
    from wmsched_llm.multinode.routing import run, build_parser
    common, predictor = arguments(tmp_path, predictor_case)
    conf = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(conf.read_text())
    cfg.update(world_model_checkpoint='missing-default.pt', epochs=1)
    conf.write_text(yaml.safe_dump(cfg))
    result = run(build_parser().parse_args(common+['--world-model-checkpoint', str(predictor),
        '--out-dir', str(tmp_path/'trained')]))
    moved = tmp_path/'relocated'
    moved.mkdir()
    shutil.copy2(tmp_path/'data.pt', moved/'data.pt')
    shutil.copy2(predictor, moved/predictor.name)
    shutil.copy2(tmp_path/'trained/best.pt', moved/'policy.pt')
    predictor.rename(tmp_path/'old-unused.pt')
    frozen = run(build_parser().parse_args(['--config', str(conf), '--dataset', str(moved/'data.pt'),
        '--device', 'cpu', '--evaluate-only', '--checkpoint', str(moved/'policy.pt'),
        '--out-dir', str(tmp_path/'frozen-moved')]))
    assert frozen['binding'] == result['binding']
