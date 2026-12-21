"""Sequential shared-quality predictor comparison, with all failures retained."""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
from pathlib import Path
import time
import traceback

import torch
import yaml

from . import experiment
from .matched_predictors import compose, PROTOCOL
from ..world_model.replay import sha256


def _row(method, seed, metrics, *, status, **extra):
    values = metrics['validation']
    return dict(method=method, seed=seed, status=status,
        quality_pass=metrics['quality_constraint']['satisfied'],
        joint=values['joint_satisfaction_rate'], mean_latency_s=values['mean_latency_s'],
        p95_latency_s=values['p95_latency_s'], probes=values['successful_probes'], **extra)


def _references(root, config, seeds, dataset_hash, quality_hash, *, diagnostics=None):
    paths = list(root.glob('predicted_runner_up_cuda_*/metrics.json'))
    paths += list(root.glob('guarded_seed*/risk_quality/metrics.json'))
    rows, selected = [], set()
    for path in sorted(paths, key=lambda p: (p.stat().st_mtime, p.as_posix()), reverse=True):
        checkpoint = path.parent/'best.pt'
        if not checkpoint.is_file():
            continue
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        saved, binding = state.get('config', {}), state.get('binding', {})
        seed = saved.get('seed')
        if (seed not in seeds or seed in selected or saved.get('method') != 'rssm'
                or binding.get('dataset_sha256') != dataset_hash
                or binding.get('world_model_sha256') != quality_hash):
            continue
        excluded = {'seed', 'method', 'world_model_checkpoint', 'matched_guard_controls'}
        expected = dict(config, enable_probe=config.get('enable_probe', True))
        if ({key: value for key, value in saved.items() if key not in excluded}
                != {key: value for key, value in expected.items() if key not in excluded}):
            continue
        metrics = json.loads(path.read_text(encoding='utf-8'))
        if (metrics.get('binding') != binding or metrics.get('method') != 'rssm'
                or metrics.get('mode') not in ('routing_training', 'frozen_routing')):
            raise ValueError('Reference checkpoint/report binding mismatch: '+str(path))
        if path.parent.name == 'risk_quality':
            summary_path = path.parent.parent/'summary.json'
            summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
            arm = summary.get('arms', {}).get('risk_quality', {})
            verification = (summary.get('protocol') == 'same_stream_quality_grpo_experiment_v1'
                and summary.get('world_model_sha256') == quality_hash
                and arm.get('frozen_decisions_match') is True
                and arm.get('initialization_metrics_match') is True
                and arm.get('quality_qualified') == metrics['quality_constraint']['satisfied']
                and arm.get('validation') == metrics['validation'])
            if not verification:
                if diagnostics is not None:
                    diagnostics.append(dict(source_metrics=str(path), seed=seed,
                        reason='Incomplete or inconsistent frozen experiment verification'))
                continue
        rows.append(_row('rssm', seed, metrics, status='reused_reference',
                         source_metrics=str(path), source_metrics_sha256=sha256(path),
                         source_checkpoint_sha256=sha256(checkpoint)))
        selected.add(seed)
    return rows


def _save(output, report):
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    fields = list(dict.fromkeys(key for row in report['results'] for key in row))
    with (output/'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report['results'])


def run(args):
    started = time.perf_counter()
    output = Path(args.out_dir)
    if output.exists():
        raise FileExistsError('Use a new comparison directory; never overwrite results')
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        raise ValueError('Declare distinct policy seeds in [0, 2**32)')
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError('Epoch budget must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.epochs is not None:
        config['epochs'] = args.epochs
    torch.set_num_threads(config['cpu_threads'])
    output.mkdir(parents=True)
    sources = [Path(args.config), Path(args.dataset), Path(args.quality_checkpoint),
               Path(args.mlp_checkpoint), Path(args.reset_checkpoint)]
    hashes = {str(path): sha256(path) for path in sources}
    report = dict(protocol=PROTOCOL, device=args.device, seeds=args.seeds,
        inputs=hashes, prepared={}, results=[],
        reference_policy_seeds_missing=[], reference_diagnostics=[],
        caveats=['Frozen base predictors share one identical quality head and prompt semantics.',
                 'Predictor fitting seed is fixed; listed seeds vary the GRPO policy only.',
                 'Development replay, not independent test or certified quality/safety guarantee.',
                 'Reused references are not re-evaluated by this batch.'])
    report['results'] = _references(Path(args.reference_root), config, args.seeds,
        hashes[str(Path(args.dataset))], hashes[str(Path(args.quality_checkpoint))],
        diagnostics=report['reference_diagnostics'])
    report['reference_policy_seeds_missing'] = sorted(set(args.seeds)-{
        row['seed'] for row in report['results'] if row['method'] == 'rssm'})
    _save(output, report)
    for method, source in (('mlp_capacity', args.mlp_checkpoint), ('rssm_reset', args.reset_checkpoint)):
        destination = output/'predictors'/method
        report['prepared'][method] = compose(args.dataset, args.quality_checkpoint, source,
                                             destination, method=method)
        cfg = dict(config, method=method, world_model_checkpoint=str((destination/'best.pt').resolve()))
        path = destination/'routing.yaml'
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        _save(output, report)
        for seed in args.seeds:
            name = f'{method}_seed{seed}'
            print('Starting '+name+'; live log: '+str(output/(name+'.log')), flush=True)
            if any(sha256(p) != value for p, value in hashes.items()):
                raise RuntimeError('Comparison source artifact changed')
            arguments = experiment.build_parser().parse_args([
                '--config', str(path), '--dataset', args.dataset,
                '--world-model-checkpoint', str(destination/'best.pt'),
                '--seed', str(seed), '--device', args.device, '--out-dir', str(output/name)])
            if args.epochs is not None:
                arguments.epochs = args.epochs
            with (output/(name+'.log')).open('w', encoding='utf-8') as log:
                try:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        result = experiment.run(arguments)
                    arm = result['arms']['risk_quality']
                    row = dict(method=method, seed=seed,
                        status='completed' if arm['quality_qualified'] else 'quality_failed',
                        quality_pass=arm['quality_qualified'],
                        joint=arm['validation']['joint_satisfaction_rate'],
                        mean_latency_s=arm['validation']['mean_latency_s'],
                        p95_latency_s=arm['validation']['p95_latency_s'],
                        probes=arm['validation']['successful_probes'],
                        frozen_decisions_match=arm['frozen_decisions_match'],
                        initialization_metrics_match=arm['initialization_metrics_match'],
                        source_metrics=str(output/name/'risk_quality/metrics.json'))
                except Exception as error:
                    traceback.print_exc(file=log)
                    row = dict(method=method, seed=seed, status='error',
                               quality_pass=False, error_type=type(error).__name__, error=str(error))
            report['results'].append(row)
            report['elapsed_s'] = time.perf_counter()-started
            _save(output, report)
            print(json.dumps(row), flush=True)
    if any(sha256(p) != value for p, value in hashes.items()):
        raise RuntimeError('Comparison source artifact changed')
    report['elapsed_s'] = time.perf_counter()-started
    _save(output, report)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_routing_predicted_runner_up_matched.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--quality-checkpoint', default='artifacts/multinode/request_quality_semantic_frozen_20261022/best.pt')
    base = 'artifacts/multinode/residual_cpu_audit_20261016/'
    parser.add_argument('--mlp-checkpoint', default=base+'mlp_capacity_seed2026/best.pt')
    parser.add_argument('--reset-checkpoint', default=base+'rssm_reset_seed2026/best.pt')
    parser.add_argument('--reference-root', default='runs/routing')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2026, 2027, 2028])
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    report = run(args)
    print('Summary: '+str(Path(args.out_dir)/'summary.csv'))
    raise SystemExit(0 if all(row['status'] in ('completed', 'reused_reference')
                             and row['quality_pass'] for row in report['results']) else 3)
