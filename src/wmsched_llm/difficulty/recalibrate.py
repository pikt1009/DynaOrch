"""Repair hierarchical calibration from saved validation logits; never train."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .train import (LABEL_NAMES, RECORD_KEY, _classification_metrics,
                    _per_dataset_metrics, _sha256, fit_temperature)
from .estimator import correct_hierarchical_bot_logits


def _training_bot_offsets(state):
    weights = state.get('training_weights')
    if not isinstance(weights, dict) or weights.get('task_order') != ['gsm8k', 'mbpp']:
        raise ValueError('Bot correction requires math/code training weights in checkpoint')
    values = np.asarray(weights.get('bot_weights', []), dtype=np.float64)
    if values.shape != (2, 2) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Bot correction requires finite, positive binary training weights')
    return (np.log(values[:, 1]) - np.log(values[:, 0])).tolist()


def run_recalibration(args):
    source, output = Path(args.run_dir), Path(args.out_dir)
    if source.resolve() == output.resolve() or (output.exists() and any(output.iterdir())):
        raise FileExistsError("Use a new, empty output directory; the original run is preserved")
    names = ['best.pt', 'validation_logits.npy', 'validation_targets.npy',
             'predictions.parquet', 'metrics.json']
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    state = torch.load(source / 'best.pt', map_location='cpu', weights_only=True)
    if state.get('classifier_type') != 'hierarchical':
        raise ValueError("This repair is only for hierarchical checkpoints")
    if state.get('label_names') != list(LABEL_NAMES):
        raise ValueError("Checkpoint label order does not match")
    logits = np.load(source / 'validation_logits.npy', allow_pickle=False)
    targets = np.load(source / 'validation_targets.npy', allow_pickle=False)
    frame = pd.read_parquet(source / 'predictions.parquet')
    if (targets.ndim != 1 or targets.dtype.kind not in 'iu'
            or logits.shape != (len(targets), 5) or not len(targets)
            or not np.isfinite(logits).all() or not np.isin(targets, np.arange(5)).all()):
        raise ValueError("Invalid saved validation logits or targets")
    if (len(frame) != len(targets) or set(frame['split']) != {'validation'}
            or frame.duplicated(RECORD_KEY).any()
            or not np.array_equal(frame['label_index'].to_numpy(), targets)
            or frame['label'].tolist() != [LABEL_NAMES[i] for i in targets]):
        raise ValueError("Saved records do not align with validation targets")
    report = json.loads((source / 'metrics.json').read_text(encoding='utf-8'))
    if report['best_epoch'] != state['epoch']:
        raise ValueError("Checkpoint epoch does not match saved logits run")
    old_method = state.get('calibration_method', 'head_temperature')
    codes = frame['dataset'].map({'gsm8k': 0, 'mbpp': 1}).to_numpy()
    if not np.isfinite(codes).all():
        raise ValueError('Bot correction supports only gsm8k/math and mbpp/code')
    old_offsets = state.get('bot_logit_offsets')
    if old_offsets is not None and state.get('bot_prior_correction') != 'training_weight_v1':
        raise ValueError('Unknown bot prior correction')
    old_logits = correct_hierarchical_bot_logits(torch.as_tensor(logits), codes, old_offsets).numpy()
    before, old_probabilities, old_predictions = _classification_metrics(
        old_logits, targets, float(state['temperature']), 'hierarchical', calibration_method=old_method)
    if (not np.allclose(frame[[f'prob_{name}' for name in LABEL_NAMES]].to_numpy(),
                        old_probabilities, atol=1e-6)
            or not np.array_equal(frame['predicted_index'].to_numpy(), old_predictions)
            or abs(before['macro_f1'] - report['calibrated']['macro_f1']) > 1e-8):
        raise ValueError("Saved predictions/metrics and checkpoint calibration disagree")
    offsets = _training_bot_offsets(state) if getattr(args, 'correct_bot_prior', False) else old_offsets
    corrected_logits = correct_hierarchical_bot_logits(torch.as_tensor(logits), codes, offsets).numpy()
    uncalibrated, _, base_predictions = _classification_metrics(corrected_logits, targets, 1., 'hierarchical')
    method = 'joint_log_probability'
    temperature = fit_temperature(corrected_logits, targets, 'hierarchical', method)
    after, probabilities, predictions = _classification_metrics(
        corrected_logits, targets, temperature, 'hierarchical', calibration_method=method)
    if not np.array_equal(base_predictions, predictions):
        raise RuntimeError("Joint calibration changed class rankings")
    report.update(mode='validation_recalibration', classifier_type='hierarchical',
                  calibration_method=method, temperature=temperature,
                  threshold_constraint_satisfied=None, uncalibrated=uncalibrated,
                  calibrated=after, previous_calibrated=before, validation_size=len(targets),
                  metric_schema='bot_separate_v1',
                  interpretation='Same validation set reused; not independent evaluation')
    if offsets is not None:
        report.update(bot_prior_correction='training_weight_v1', bot_logit_offsets=offsets,
                      correction_scope='Binary bot head only; capability scores remain cost-weighted')
    rate = after['ordinary_severe_underestimation_rate']
    cap = state['config'].get('threshold_max_severe_underestimation_rate', .075)
    report['ordinary_severe_cap_satisfied'] = None if rate is None else rate <= cap
    report['per_dataset'] = _per_dataset_metrics(corrected_logits, targets, frame['dataset'], temperature,
                                                'hierarchical', calibration_method=method)
    for item in report['per_dataset'].values():
        task_rate = item['ordinary_severe_underestimation_rate']
        item['ordinary_severe_cap_satisfied'] = None if task_rate is None else task_rate <= cap
    report['per_task_ordinary_severe_caps_satisfied'] = all(
        item['ordinary_severe_cap_satisfied'] is True for item in report['per_dataset'].values())
    frame['predicted_index'] = predictions
    frame['predicted_label'] = [LABEL_NAMES[i] for i in predictions]
    frame['confidence'] = probabilities.max(axis=1)
    for i, name in enumerate(LABEL_NAMES):
        frame[f'prob_{name}'] = probabilities[:, i]
    manifest = {'mode': 'validation_recalibration', 'weights_updated': False,
                'calibration_fitted': True, 'validation_reused': True,
                'original_run': str(source.resolve()),
                'inputs': [{'path': str(source / name), 'sha256': _sha256(source / name)}
                           for name in names]}
    if offsets is not None:
        manifest.update(bot_prior_correction='training_weight_v1', bot_logit_offsets=offsets,
                        offset_source='checkpoint.training_weights; not validation class counts')
        state.update(bot_prior_correction='training_weight_v1', bot_logit_offsets=offsets)
    state.update(calibration_method=method, temperature=temperature)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / 'best.pt')
    frame.to_parquet(output / 'predictions.parquet', index=False)
    for name in ['validation_logits.npy', 'validation_targets.npy', 'training_history.csv',
                 'resolved_config.yaml']:
        if (source / name).is_file():
            shutil.copy2(source / name, output / name)
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    pd.DataFrame(matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
        output / 'confusion_matrix.csv', index_label='true_label')
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'saved_to': str(output), 'weights_updated': False,
                      'before_macro_f1': before['macro_f1'], 'after_macro_f1': after['macro_f1'],
                      'accuracy': after['accuracy'], 'bot_miss_rate': after['bot_miss_rate'],
                      'ordinary_as_bot_rate': after['ordinary_as_bot_rate'],
                      'ordinary_severe_underestimation_rate': after['ordinary_severe_underestimation_rate'],
                      'per_task_ordinary_severe_caps_satisfied': report['per_task_ordinary_severe_caps_satisfied'],
                      'ordinary_severe_cap_satisfied': report['ordinary_severe_cap_satisfied']}, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--correct-bot-prior', action='store_true',
                        help='Undo binary training-weight log odds; do not retrain the classifier')
    run_recalibration(parser.parse_args())


if __name__ == '__main__':
    main()
