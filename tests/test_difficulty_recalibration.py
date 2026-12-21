import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from wmsched_llm.difficulty import estimator, train


def test_joint_probability_temperature_preserves_argmax_and_runtime_parity():
    logits = np.array([[.4, .3, .2, .1, -.2], [2., 0., -2., -4., -1.]])
    base = train._class_probabilities(logits, 1., 'hierarchical')
    for temperature in (.2, .6, 2., 10.):
        actual = train._class_probabilities(
            logits, temperature, 'hierarchical', calibration_method='joint_log_probability')
        assert np.array_equal(base.argmax(1), actual.argmax(1))
        assert np.allclose(actual.sum(1), 1.)
        runtime = estimator.DifficultyEstimator.__new__(estimator.DifficultyEstimator)
        runtime.classifier_type = 'hierarchical'
        runtime.calibration_temperature = temperature
        runtime.calibration_method = 'joint_log_probability'
        assert np.allclose(runtime.class_probabilities(torch.tensor(logits / temperature)), actual)


def test_legacy_checkpoint_probability_semantics_are_unchanged():
    runtime = estimator.DifficultyEstimator.__new__(estimator.DifficultyEstimator)
    runtime.classifier_type = 'hierarchical'
    runtime.calibration_temperature = .6
    logits = torch.tensor([[.4, .3, .2, .1, -.2]])
    expected = estimator.hierarchical_logits_to_class_probabilities(logits / .6)
    assert torch.allclose(runtime.class_probabilities(logits / .6), expected)
    assert np.allclose(train._class_probabilities(logits.numpy(), .6, 'hierarchical'), expected)


@pytest.fixture
def saved_run(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    logits = np.array([[.4, .3, .2, .1, -.2], [2., 0., -2., -4., -1.],
                       [0., 1., 2., 3., 1.], [1., 2., 0., -1., -2.],
                       [1., 0., 3., -1., -3.]])
    targets = np.arange(5)
    np.save(source / 'validation_logits.npy', logits)
    np.save(source / 'validation_targets.npy', targets)
    metrics, probabilities, predictions = train._classification_metrics(logits, targets, .6, 'hierarchical')
    frame = pd.DataFrame({'dataset': ['gsm8k'] * 3 + ['mbpp'] * 2,
                          'split': ['validation'] * 5, 'request_id': list('abcde'),
                          'label_index': targets, 'label': train.LABEL_NAMES,
                          'predicted_index': predictions})
    for i, name in enumerate(train.LABEL_NAMES):
        frame[f'prob_{name}'] = probabilities[:, i]
    frame.to_parquet(source / 'predictions.parquet')
    state = {'classifier_type': 'hierarchical', 'temperature': .6, 'epoch': 1,
             'model': {'weight': torch.tensor([1., 2.])},
             'label_names': list(train.LABEL_NAMES),
             'config': {'threshold_max_severe_underestimation_rate': .075}}
    torch.save(state, source / 'best.pt')
    (source / 'metrics.json').write_text(json.dumps({'best_epoch': 1, 'calibrated': metrics}))
    return source, tmp_path / 'recalibrated'


def test_recalibration_reuses_logits_preserves_weights_and_refuses_overwrite(saved_run, monkeypatch):
    from wmsched_llm.difficulty import recalibrate
    source, destination = saved_run
    before = hashlib.sha256((source / 'best.pt').read_bytes()).hexdigest()
    monkeypatch.setattr(torch.optim, 'AdamW', lambda *a, **k: pytest.fail('must not train'))
    args = SimpleNamespace(run_dir=str(source), out_dir=str(destination))
    recalibrate.run_recalibration(args)
    assert hashlib.sha256((source / 'best.pt').read_bytes()).hexdigest() == before
    original = torch.load(source / 'best.pt', weights_only=False)
    fixed = torch.load(destination / 'best.pt', weights_only=False)
    assert torch.equal(original['model']['weight'], fixed['model']['weight'])
    assert fixed['calibration_method'] == 'joint_log_probability'
    report = json.loads((destination / 'metrics.json').read_text())
    assert report['calibrated']['macro_f1'] == report['uncalibrated']['macro_f1']
    assert report['calibrated']['nll'] <= report['uncalibrated']['nll'] + 1e-8
    manifest = json.loads((destination / 'manifest.json').read_text())
    assert manifest['weights_updated'] is False
    assert manifest['validation_reused'] is True
    with pytest.raises(FileExistsError):
        recalibrate.run_recalibration(args)


@pytest.mark.parametrize('bad_split', [False, True])
def test_recalibration_rejects_misaligned_or_test_records(saved_run, bad_split):
    from wmsched_llm.difficulty import recalibrate
    source, destination = saved_run
    frame = pd.read_parquet(source / 'predictions.parquet')
    if bad_split:
        frame['split'] = 'test'
    else:
        frame['label_index'] = frame['label_index'].to_numpy()[::-1]
    frame.to_parquet(source / 'predictions.parquet')
    with pytest.raises(ValueError):
        recalibrate.run_recalibration(SimpleNamespace(run_dir=str(source), out_dir=str(destination)))
    assert not destination.exists()


def test_bot_weight_correction_recovers_binary_posterior_and_keeps_level_logits():
    prior = torch.tensor([.05, .2], dtype=torch.float64)
    offsets = [np.log(31.), np.log(4.)]
    logits = torch.zeros((2, 5), dtype=torch.float64)
    logits[:, 4] = torch.logit(prior) + torch.tensor(offsets)
    original = logits.clone()
    corrected = estimator.correct_hierarchical_bot_logits(logits, torch.tensor([[0.], [1.]]), offsets)
    assert torch.allclose(corrected[:, 4].sigmoid(), prior)
    assert torch.equal(corrected[:, :4], original[:, :4])
    assert torch.equal(logits, original)
    runtime = estimator.DifficultyEstimator.__new__(estimator.DifficultyEstimator)
    runtime.classifier_type = 'hierarchical'
    runtime.calibration_temperature = 1.7
    runtime.calibration_method = 'joint_log_probability'
    runtime.bot_logit_offsets = offsets
    expected = estimator.calibrated_hierarchical_probabilities(corrected, 1.7, 'joint_log_probability')
    assert torch.allclose(runtime.class_probabilities(logits / 1.7, torch.tensor([0, 1])), expected)


@pytest.mark.parametrize('codes,offsets', [
    (None, [1., 2.]), ([0., .5], [1., 2.]), ([0, 2], [1., 2.]),
    ([0], [1., 2.]), ([0, 1], [1.]), ([0, 1], [float('nan'), 2.]),
])
def test_bot_weight_correction_rejects_invalid_task_or_offset(codes, offsets):
    with pytest.raises(ValueError):
        estimator.correct_hierarchical_bot_logits(torch.zeros(2, 5), codes, offsets)


def test_prior_repair_is_explicit_reusable_and_never_changes_weights(saved_run, monkeypatch):
    from wmsched_llm.difficulty import recalibrate
    source, destination = saved_run
    state = torch.load(source / 'best.pt', weights_only=False)
    state['training_weights'] = {'task_order': ['gsm8k', 'mbpp'],
                                 'bot_weights': [[1., 31.], [1., 4.]]}
    torch.save(state, source / 'best.pt')
    monkeypatch.setattr(torch.optim, 'AdamW', lambda *a, **k: pytest.fail('must not train'))
    recalibrate.run_recalibration(SimpleNamespace(
        run_dir=str(source), out_dir=str(destination), correct_bot_prior=True))
    fixed = torch.load(destination / 'best.pt', weights_only=False)
    assert np.allclose(fixed['bot_logit_offsets'], np.log([31., 4.]))
    assert torch.equal(fixed['model']['weight'], state['model']['weight'])
    raw = np.load(destination / 'validation_logits.npy')
    assert np.array_equal(raw, np.load(source / 'validation_logits.npy'))
    corrected = estimator.correct_hierarchical_bot_logits(
        torch.tensor(raw), [0, 0, 0, 1, 1], fixed['bot_logit_offsets'])
    expected = estimator.calibrated_hierarchical_probabilities(
        corrected, fixed['temperature'], 'joint_log_probability').numpy()
    frame = pd.read_parquet(destination / 'predictions.parquet')
    assert np.allclose(frame[[f'prob_{name}' for name in train.LABEL_NAMES]], expected)
    report = json.loads((destination / 'metrics.json').read_text())
    assert report['bot_prior_correction'] == 'training_weight_v1'
    assert all('ordinary_severe_cap_satisfied' in item for item in report['per_dataset'].values())
    second = destination.parent / 'second'
    recalibrate.run_recalibration(SimpleNamespace(
        run_dir=str(destination), out_dir=str(second), correct_bot_prior=True))
    again = pd.read_parquet(second / 'predictions.parquet')
    assert np.allclose(again[[f'prob_{name}' for name in train.LABEL_NAMES]], expected)


@pytest.mark.parametrize('weights', [None, {'task_order': ['mbpp', 'gsm8k'], 'bot_weights': [[1, 2], [1, 3]]},
                                    {'task_order': ['gsm8k', 'mbpp'], 'bot_weights': [[0, 2], [1, 3]]}])
def test_prior_repair_requires_valid_training_weights(saved_run, weights):
    from wmsched_llm.difficulty import recalibrate
    source, destination = saved_run
    state = torch.load(source / 'best.pt', weights_only=False)
    state['training_weights'] = weights
    torch.save(state, source / 'best.pt')
    with pytest.raises(ValueError, match='training weights'):
        recalibrate.run_recalibration(SimpleNamespace(
            run_dir=str(source), out_dir=str(destination), correct_bot_prior=True))
    assert not destination.exists()
