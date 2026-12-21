"""One-command training and exact frozen checks for the same-stream protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import yaml

from . import routing
from ..world_model.replay import sha256


TRACE_FIELDS = ['episode', 'step', 'instance_key', 'node_id', 'used_probe', 'quality',
                'joint_satisfied', 'latency_s']


def _same_metrics(expected, actual):
    for key, value in expected.items():
        if key != 'mean_decision_compute_ms' and actual[key] != value:
            raise RuntimeError(f'Frozen metric mismatch: {key}')


def run(args):
    started = time.perf_counter()
    output = Path(args.out_dir)
    if output.exists():
        raise FileExistsError('Use a new experiment directory; prior results are never overwritten')
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if (config.get('quality_evaluation_reference') != 'same_stream'
            or not config.get('quality_constraint') or not config.get('latency_risk')
            or not (config.get('warmstart_epochs', 0) > 0
                    or config.get('teacher_score_prior') is True)):
        raise ValueError('This entry requires same_stream quality constraints, risk and teacher initialization')
    common = ['--config', args.config, '--dataset', args.dataset, '--device', args.device]
    for name in ('world_model_checkpoint', 'epochs', 'episodes_per_epoch', 'seed'):
        if getattr(args, name) is not None:
            common += ['--'+name.replace('_', '-'), str(getattr(args, name))]
    source_hashes = {name: sha256(name) for name in (args.config, args.dataset)}
    predictor_hash = None
    if config.get('method', 'rssm') not in ('analytic', 'none'):
        predictor_path = routing._predictor_path(args.world_model_checkpoint or config['world_model_checkpoint'], args.dataset)
        predictor_hash = sha256(predictor_path)
        source_hashes[str(predictor_path)] = predictor_hash
    output.mkdir(parents=True)
    report = dict(protocol='same_stream_quality_grpo_experiment_v1', device=args.device,
        inputs=source_hashes, world_model_sha256=predictor_hash, arms={},
        caveat='Logical-node replay; passing does not establish paper SOTA or real deployment.')
    arms = [('risk_quality', [])]
    if args.with_no_risk:
        arms.append(('no_risk_quality', ['--disable-latency-risk']))
    for name, switches in arms:
        if any(sha256(path) != value for path, value in source_hashes.items()):
            raise RuntimeError('Experiment inputs changed before the next arm')
        trained_path = output/name
        print('stage=train arm='+name+' output='+str(trained_path),flush=True)
        trained = routing.run(routing.build_parser().parse_args(common+switches+['--out-dir', str(trained_path)]))
        if trained['binding']['world_model_sha256'] != predictor_hash:
            raise RuntimeError('Matched arm used a different predictor')
        # Frozen runs obtain flags from the checkpoint, never from a train-time ablation switch.
        frozen_path = output/(name+'_frozen')
        print('stage=frozen_best arm='+name+' output='+str(frozen_path),flush=True)
        frozen = routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(trained_path/'best.pt'), '--out-dir', str(frozen_path)]))
        _same_metrics(trained['validation'], frozen['validation'])
        if frozen['quality_constraint'] != trained['quality_constraint'] or frozen['weights_updated']:
            raise RuntimeError('Frozen quality protocol or weight-update mismatch')
        before = pd.read_parquet(trained_path/'validation_decisions.parquet')[TRACE_FIELDS]
        after = pd.read_parquet(frozen_path/'validation_decisions.parquet')[TRACE_FIELDS]
        if not before.equals(after):
            raise RuntimeError('Frozen factual routing decisions differ')
        print('stage=frozen_initialization arm='+name,flush=True)
        initial = routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(trained_path/'initialization.pt'), '--out-dir', str(output/(name+'_initialization_frozen'))]))
        _same_metrics(trained['initial_validation'], initial['validation'])
        if initial['quality_constraint']['per_task'] != trained['warmstart_only_quality_constraint']['per_task']:
            raise RuntimeError('Pure initialization quality comparison mismatch')
        report['arms'][name] = dict(quality_qualified=trained['quality_constraint']['satisfied'],
            validation=trained['validation'], per_task_quality=trained['quality_constraint']['per_task'],
            evaluation_reference=trained['quality_constraint']['reference'],
            training_quality_targets=trained['training_quality_constraint']['reference']['targets'],
            best_epoch=trained['best_epoch'], training_elapsed_s=trained['elapsed_s'],
            frozen_decisions_match=True, initialization_metrics_match=True,
            warmstart_only_quality=trained['warmstart_only_quality_constraint'],
            checkpoint=str(trained_path/'best.pt'))
        if any(sha256(path) != value for path, value in source_hashes.items()):
            raise RuntimeError('Experiment inputs changed')
        report['elapsed_s'] = time.perf_counter()-started
        (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('stage=complete arm='+name+' quality_qualified='+str(report['arms'][name]['quality_qualified']),flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_routing_same_stream.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--world-model-checkpoint')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--episodes-per-epoch', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--with-no-risk', action='store_true')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    result = run(build_parser().parse_args())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(arm['quality_qualified'] for arm in result['arms'].values()) else 3)
