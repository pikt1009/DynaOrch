"""Audit frozen forecasts without training, generation, or future-state leakage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .diagnostics import (evaluate_open_loop, fit_linear_baseline, latency_metrics,
                          linear_latency)
from .features import RunningNormalizer
from .replay import SCHEMA, STATE_NAMES, sha256
from .rssm import RSSM
from .trainer import evaluate_rssm_sequences


def run(args):
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    if args.cpu_threads < 1:
        raise ValueError('CPU thread count must be positive')
    torch.set_num_threads(args.cpu_threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    dataset = torch.load(args.dataset, map_location='cpu', weights_only=True)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    registry_hash = hashlib.sha256(json.dumps(dataset['registry'], separators=(',', ':')).encode()).hexdigest()
    metadata = saved.get('metadata', {})
    if (dataset.get('schema') != SCHEMA or dataset.get('state_names') != STATE_NAMES
            or saved.get('training_protocol') != 'recurrent_prior_supervision_v1'
            or metadata.get('state_names') != STATE_NAMES
            or metadata.get('dataset_sha256') != sha256(args.dataset)
            or metadata.get('candidate_registry_hash') != registry_hash):
        raise ValueError('Checkpoint dataset/registry/state/protocol does not match')
    source = dataset['batches']['validation']
    rows = pd.read_parquet(args.transitions)
    frame = rows[rows.replay_split == 'validation'].sort_values(['episode', 'step']).copy()
    n, steps = source['state'].shape[:2]
    expected = np.column_stack([np.repeat(np.arange(n), steps), np.tile(np.arange(steps), n)])
    if (len(frame) != n * steps or not np.array_equal(frame[['episode', 'step']].to_numpy(), expected)
            or not np.allclose(frame.total_latency_s, torch.expm1(source['latency']).numpy().ravel(), atol=1e-3)
            or not np.array_equal(frame.strict_quality, source['quality'].numpy().ravel())
            or not np.array_equal(frame.instance_key.astype(str),
                np.array(dataset['registry'])[source['action'].argmax(-1).numpy().ravel()])):
        raise ValueError('Audit rows do not match validation tensor order/targets/actions')
    model = RSSM(**saved['model_config']).to(args.device)
    model.load_state_dict(saved['model'])
    normalizer = RunningNormalizer(model.state_dim)
    normalizer.mean, normalizer.std = saved['normalizer']['mean'], saved['normalizer']['std']
    batch = {key: value.to(args.device) for key, value in source.items()}
    evaluated = evaluate_rssm_sequences(model, batch, normalizer, seed=int(saved['seed']), return_predictions=True)
    predictions = evaluated['predictions']
    frame['wm_latency_s'] = torch.expm1(predictions['latency']).numpy().ravel()
    frame['profile_latency_s'] = source['baseline_latency'].numpy().ravel()
    frame['linear_latency_s'] = linear_latency(source, fit_linear_baseline(dataset)).numpy().ravel()
    frame['quality_probability'] = predictions['quality_prob'].numpy().ravel()
    frame['violation_probability'] = predictions['constraint_violation_prob'].numpy().ravel()
    frame['deadline_s'] = source['state'][:, :, STATE_NAMES.index('deadline_s')].numpy().ravel()

    def score(part):
        truth = torch.tensor(part.total_latency_s.to_numpy())
        deadline = torch.tensor(part.deadline_s.to_numpy())
        result = dict(samples=len(part), actual_mean_s=float(part.total_latency_s.mean()),
            actual_p95_s=float(part.total_latency_s.quantile(.95)),
            deadline_violation_rate=float((part.total_latency_s > part.deadline_s).mean()),
            strict_success_rate=float(part.strict_quality.mean()),
            quality_brier=float(((part.quality_probability - part.strict_quality) ** 2).mean()))
        for name, column in [('world_model', 'wm_latency_s'), ('profile', 'profile_latency_s'), ('train_fitted_linear', 'linear_latency_s')]:
            result[name] = latency_metrics(torch.tensor(part[column].to_numpy()), truth, deadline)
        return result

    report = dict(mode='frozen_forecast_diagnostic', weights_updated=False, device=args.device,
        checkpoint_sha256=sha256(args.checkpoint), dataset_sha256=sha256(args.dataset),
        validation=evaluated['metrics'],
        baseline_fit='ridge regression; all fitting and scaling on training replay only',
        groups=dict(all=score(frame),
            by_load={str(key): score(part) for key, part in frame.groupby('offered_load')},
            by_dataset={str(key): score(part) for key, part in frame.groupby('dataset')},
            by_candidate={str(key): score(part) for key, part in frame.groupby('instance_key')}),
        open_loop=dict(protocol='logged-action-conditioned persistence scenario; no future states or posterior feedback inside horizon',
            unknown_future_context='request features, arrival statistics and completion telemetry persist from origin',
            modeled_state_feedback='predicted queue, work, busy, memory; known planned previous action',
            limitations='same validation set; not an independent test or proof of routing benefit; future logged actions are supplied plans',
            horizons=evaluate_open_loop(model, batch, normalizer, horizons=tuple(args.horizons), seed=int(saved['seed']))),
        provenance=dataset.get('provenance', {}))
    output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output / 'predictions.parquet', index=False)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / 'manifest.json').write_text(json.dumps(dict(
        inputs=[dict(path=str(path), sha256=sha256(path)) for path in (args.dataset, args.transitions, args.checkpoint)],
        outputs=[dict(path=str(output / name), sha256=sha256(output / name)) for name in ('metrics.json', 'predictions.parquet')]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--transitions', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--horizons', type=int, nargs='+', default=[1, 3, 5])
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    result = run(args)
    print(json.dumps(dict(saved_to=args.out_dir,
                         all=result['groups']['all'], open_loop=result['open_loop']), indent=2))
