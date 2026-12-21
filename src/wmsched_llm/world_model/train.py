"""Train a recurrent RSSM and score forecasts before consuming future feedback."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from .features import RunningNormalizer
from .replay import SCHEMA, STATE_NAMES, sha256
from .rssm import RSSM
from .trainer import evaluate_rssm_sequences, train_rssm_sequences
from .diagnostics import fit_linear_baseline, linear_latency


def baselines(dataset, phase):
    batch = dataset['batches'][phase]
    state = batch['state']
    quality = torch.zeros_like(batch['quality'])
    actions = batch['action'].argmax(-1)
    for task, name in [(0, 'gsm8k'), (1, 'mbpp')]:
        for action, key in enumerate(dataset['registry']):
            mask = (state[:, :, STATE_NAMES.index('task_code')] == task) & (actions == action)
            quality[:, :, 0][mask] = dataset['quality_baseline'][name][key]
    linear = linear_latency(batch, fit_linear_baseline(dataset))
    return dict(latency_mae_ms=float((batch['baseline_latency'] - torch.expm1(batch['latency'])).abs().mean() * 1000),
                train_fitted_linear_latency_mae_ms=float((linear - torch.expm1(batch['latency']).cpu()).abs().mean() * 1000),
                queue_count_mae=float((state[:, :, :1] - torch.expm1(batch['queue_state'])).abs().mean()),
                quality_brier=float(((quality - batch['quality']) ** 2).mean()),
                quality_binary_accuracy=float(((quality >= .5) == batch['quality']).float().mean()),
                description=('training-task-length work estimate' if dataset.get('queue_work_contract') else 'profile work estimate')
                    + '; training-only observable-feature ridge regression; queue persistence; training-only task/candidate success prevalence')


def run(args):
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError('epochs override must be positive')
    if args.cpu_threads is not None and args.cpu_threads <= 0:
        raise ValueError('cpu threads must be positive')
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    elif args.device == 'cpu':
        torch.set_num_threads(int(config.get('cpu_threads', 4)))
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; CPU training is supported')
    dataset = torch.load(args.dataset, map_location='cpu', weights_only=True)
    if dataset.get('schema') != SCHEMA or dataset.get('state_names') != STATE_NAMES:
        raise ValueError('Incompatible replay schema or state order')
    dataset_hash = sha256(args.dataset)
    registry_hash = hashlib.sha256(json.dumps(dataset['registry'], separators=(',', ':')).encode()).hexdigest()
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    phase = 'validation'
    source = dataset['batches'][phase]
    validation = {key: value.to(args.device) for key, value in source.items()}
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen evaluation requires --checkpoint')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if (saved.get('training_protocol') != 'recurrent_prior_supervision_v1'
                or saved.get('metadata', {}).get('dataset_sha256') != dataset_hash
                or saved['metadata'].get('candidate_registry_hash') != registry_hash):
            raise ValueError('Checkpoint dataset/registry/protocol does not match')
        model = RSSM(**saved['model_config']).to(args.device)
        model.load_state_dict(saved['model'])
        normalizer = RunningNormalizer(model.state_dim)
        normalizer.mean, normalizer.std = saved['normalizer']['mean'], saved['normalizer']['std']
        metrics = evaluate_rssm_sequences(model, validation, normalizer, seed=int(saved['seed']))['metrics']
        report = dict(mode='frozen_validation_recheck', weights_updated=False, metrics=metrics,
                      baseline=baselines(dataset, phase), provenance=dataset['provenance'])
    else:
        torch.manual_seed(int(config['seed']))
        model = RSSM(state_dim=len(STATE_NAMES), observation_dim=len(STATE_NAMES),
                     action_dim=len(dataset['registry']), hidden_dim=int(config['hidden_dim']),
                     latent_dim=int(config['latent_dim']), beta=float(config['beta'])).to(args.device)
        training = {key: value.to(args.device) for key, value in dataset['batches']['train'].items()}
        normalizer = RunningNormalizer(len(STATE_NAMES))
        trained = train_rssm_sequences(model, training, validation,
            epochs=args.epochs if args.epochs is not None else int(config['epochs']), batch_size=int(config['batch_size']),
            checkpoint_path=output / 'best.pt', normalizer=normalizer,
            learning_rate=float(config['learning_rate']), patience=int(config['patience']),
            seed=int(config['seed']), metadata=dict(dataset_sha256=dataset_hash,
                candidate_registry_hash=registry_hash, state_names=STATE_NAMES,
                queue_work_contract=dataset.get('queue_work_contract'),
                resource_names=dataset['resource_names'], provenance=dataset['provenance']))
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(trained.pop('history')).to_csv(output / 'training_history.csv', index=False)
        report = dict(mode='world_model_pretraining', **trained,
                      baseline=baselines(dataset, phase), provenance=dataset['provenance'],
                      forecast_protocol='prior first; posterior feedback assimilated only afterward')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    inputs = [Path(args.config), Path(args.dataset)]
    if args.evaluate_only:
        inputs.append(Path(args.checkpoint))
    (output / 'manifest.json').write_text(json.dumps(dict(
        inputs=[dict(path=str(path), sha256=sha256(path)) for path in inputs],
        outputs=[dict(path=str(path), sha256=sha256(path)) for path in output.iterdir() if path.is_file()]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/world_model_autodl.yaml')
    parser.add_argument('--dataset', default='artifacts/world_model/replay_v1/replay.pt')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--cpu-threads', type=int)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--checkpoint')
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
