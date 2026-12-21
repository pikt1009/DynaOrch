"""Matched mechanism controls for the frozen predicted-quality-budget protocol."""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
from pathlib import Path
import statistics
import time
import traceback

import pandas as pd
import torch
import yaml

from . import routing
from .experiment import TRACE_FIELDS, _same_metrics
from ..world_model.replay import sha256


PROTOCOL = 'predicted_budget_mechanism_ablations_v1'
CHANGES = {
    'no_credit_spending': {'quality_budget_fraction': 0.,
                           'quality_budget_calibration_fractions': [0.]},
    'no_probe': {'enable_probe': False},
    'no_latency_risk': {'latency_risk': False},
}


def ablation_config(base, name):
    if name not in CHANGES:
        raise ValueError('Unknown mechanism ablation: '+str(name))
    required = dict(method='rssm', enable_probe=True, latency_risk=True,
        quality_guard=True, quality_guard_scope='predicted_budget',
        quality_budget_fraction=1., quality_constraint=True,
        quality_evaluation_reference='same_stream', quality_training_reference='same_stream',
        teacher_score_prior=True, teacher_quality_source='world_model')
    if any(base.get(key) != value for key, value in required.items()):
        raise ValueError('Use the complete frozen budget base configuration')
    if base.get('quality_budget_calibration_fractions') != [0., .5, 1.]:
        raise ValueError('Use the complete base TRAIN budget grid [0, 0.5, 1]')
    result = copy.deepcopy(base)
    result.update(copy.deepcopy(CHANGES[name]))
    return result


def _verify_sources(hashes):
    for path, digest in hashes.items():
        if not Path(path).is_file() or sha256(path) != digest:
            raise RuntimeError('Experiment source changed: '+str(path))


def _references(root, config, seeds, dataset_hash, quality_hash, *, diagnostics=None):
    """Only verified budget experiments qualify; fitted TRAIN fractions may differ."""
    paths = list(root.glob('guarded_seed*_budget_*/risk_quality/metrics.json'))
    rows, selected = [], set()
    excluded = {'seed','method','world_model_checkpoint','matched_guard_controls','quality_budget_fraction'}
    expected = {key:value for key,value in config.items() if key not in excluded}
    grid = config['quality_budget_calibration_fractions']
    for path in sorted(paths, key=lambda p:(p.stat().st_mtime,p.as_posix()), reverse=True):
        checkpoint = path.parent/'best.pt'
        summary_path = path.parent.parent/'summary.json'
        if not checkpoint.is_file() or not summary_path.is_file():
            continue
        state = torch.load(checkpoint,weights_only=True,map_location='cpu')
        saved, binding = state.get('config',{}),state.get('binding',{})
        seed = saved.get('seed')
        if (seed not in seeds or seed in selected or saved.get('method') != 'rssm'
                or binding.get('dataset_sha256') != dataset_hash
                or binding.get('world_model_sha256') != quality_hash
                or {key:value for key,value in saved.items() if key not in excluded} != expected):
            continue
        teacher = state.get('teacher_quality_calibration',{})
        calibration = teacher.get('guard_calibration',{})
        fraction = saved.get('quality_budget_fraction')
        fitted = (fraction in grid and binding.get('quality_guard_scope') == 'predicted_budget'
            and binding.get('quality_budget_fraction') == fraction
            and teacher.get('quality_budget_fraction') == fraction
            and calibration.get('protocol') == 'train_only_predicted_quality_budget_search_v1'
            and calibration.get('selection_split') == 'train'
            and calibration.get('feasible_candidate_found') is True
            and [item.get('fraction') for item in calibration.get('candidates',[])] == grid
            and teacher.get('training_quality',{}).get('satisfied') is True
            and binding.get('quality_teacher_state_sha256') == routing.digest(teacher))
        metrics = json.loads(path.read_text(encoding='utf-8'))
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        arm = summary.get('arms',{}).get('risk_quality',{})
        quality = metrics.get('quality_constraint',{})
        verified = (fitted and metrics.get('binding') == binding and metrics.get('method') == 'rssm'
            and metrics.get('mode') in ('routing_training','frozen_routing')
            and summary.get('protocol') == 'same_stream_quality_grpo_experiment_v1'
            and summary.get('world_model_sha256') == quality_hash
            and arm.get('frozen_decisions_match') is True
            and arm.get('initialization_metrics_match') is True
            and arm.get('quality_qualified') == quality.get('satisfied')
            and arm.get('per_task_quality') == quality.get('per_task')
            and arm.get('validation') == metrics.get('validation'))
        if not verified:
            if diagnostics is not None:
                diagnostics.append(dict(source_metrics=str(path),seed=seed,
                    reason='Invalid TRAIN calibration or frozen experiment verification'))
            continue
        values = metrics['validation']
        rows.append(dict(method='rssm',seed=seed,status='reused_reference',
            quality_pass=quality['satisfied'],joint=values['joint_satisfaction_rate'],
            mean_latency_s=values['mean_latency_s'],p95_latency_s=values['p95_latency_s'],
            probes=values['successful_probes'],source_metrics=str(path),
            source_metrics_sha256=sha256(path),source_checkpoint_sha256=sha256(checkpoint),
            frozen_decisions_match=True,initialization_metrics_match=True,
            selected_budget_fraction=fraction,per_task_quality=quality['per_task']))
        selected.add(seed)
    return rows


def run_verified(config_path, dataset, device, seed, output):
    """Train only this arm, then re-evaluate its best and initialization checkpoints."""
    started = time.perf_counter()
    output = Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite an existing ablation arm')
    cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    predictor = routing._predictor_path(cfg['world_model_checkpoint'], dataset)
    inputs = [Path(config_path), Path(dataset), predictor]
    hashes = {str(path): sha256(path) for path in inputs}
    common = ['--config', str(config_path), '--dataset', str(dataset),
              '--device', device, '--seed', str(seed)]
    output.mkdir(parents=True)
    print('stage=train output='+str(output/'policy'), flush=True)
    trained = routing.run(routing.build_parser().parse_args(
        common+['--out-dir', str(output/'policy')]))
    _verify_sources(hashes)
    print('stage=frozen_best output='+str(output/'frozen'), flush=True)
    frozen = routing.run(routing.build_parser().parse_args(common+['--evaluate-only',
        '--checkpoint', str(output/'policy/best.pt'), '--out-dir', str(output/'frozen')]))
    _same_metrics(trained['validation'], frozen['validation'])
    if (trained['binding'] != frozen['binding'] or frozen['weights_updated']
            or trained['quality_constraint'] != frozen['quality_constraint']):
        raise RuntimeError('Frozen best policy binding/quality/weights mismatch')
    before = pd.read_parquet(output/'policy/validation_decisions.parquet')
    after = pd.read_parquet(output/'frozen/validation_decisions.parquet')
    fields = TRACE_FIELDS + sorted(name for name in before if name.startswith('quality_budget_'))
    if not before[fields].equals(after[fields]):
        raise RuntimeError('Frozen factual decisions or budget ledger differ')
    print('stage=frozen_initialization', flush=True)
    initial = routing.run(routing.build_parser().parse_args(common+['--evaluate-only',
        '--checkpoint', str(output/'policy/initialization.pt'),
        '--out-dir', str(output/'initialization_frozen')]))
    _same_metrics(trained['initial_validation'], initial['validation'])
    if (initial['weights_updated'] or initial['quality_constraint']['per_task']
            != trained['warmstart_only_quality_constraint']['per_task']):
        raise RuntimeError('Frozen initialization quality/weights mismatch')
    _verify_sources(hashes)
    report = dict(protocol=PROTOCOL, quality_pass=trained['quality_constraint']['satisfied'],
        validation=trained['validation'], initial_validation=trained['initial_validation'],
        quality_constraint=trained['quality_constraint'], per_dataset=trained['per_dataset'],
        per_load=trained['per_load'], binding=trained['binding'], best_epoch=trained['best_epoch'],
        inputs=hashes, frozen_decisions_match=True, initialization_metrics_match=True,
        predictor_weights_updated=trained['predictor_weights_updated'],
        training_elapsed_s=trained['elapsed_s'], elapsed_s=time.perf_counter()-started,
        source_metrics=str(output/'policy/metrics.json'),
        research_warnings=trained['research_warnings'])
    (output/'verified.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('stage=complete quality_pass='+str(report['quality_pass']), flush=True)
    return report


def _save(output, report):
    aggregates = {}
    for method in dict.fromkeys(row['method'] for row in report['results']):
        rows = [r for r in report['results'] if r['method'] == method]
        completed = [r for r in rows if 'joint' in r]
        aggregate = dict(total_rows=len(rows), completed=len(completed),
            errors=sum(r['status'] == 'error' for r in rows),
            quality_failures=sum(r['status'] == 'quality_failed' for r in rows),
            note='Includes quality-failed numeric results; errors have no numeric metric.')
        if completed:
            aggregate.update(joint_mean=statistics.mean(r['joint'] for r in completed),
                joint_sample_sd=statistics.stdev(r['joint'] for r in completed) if len(completed)>1 else None,
                mean_latency_s=statistics.mean(r['mean_latency_s'] for r in completed),
                mean_p95_latency_s=statistics.mean(r['p95_latency_s'] for r in completed))
        aggregates[method] = aggregate
    report['aggregates'] = aggregates
    report['finished_job_count'] = sum(r['method'] != 'rssm' for r in report['results'])
    report['complete'] = (report['finished_job_count'] == report['expected_job_count']
                          and report.get('integrity_ok',True))
    report['all_qualified'] = report['complete'] and all(r['quality_pass'] and r['status'] in
        ('completed', 'reused_reference') for r in report['results'])
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    fields = list(dict.fromkeys(key for row in report['results'] for key in row))
    with (output/'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report['results']:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict,list)) else value
                             for key,value in row.items()})


def _save_checked(output,report,hashes):
    try:
        _verify_sources(hashes)
    except RuntimeError as error:
        report.update(integrity_ok=False,integrity_error=str(error))
        _save(output,report)
        raise
    _save(output,report)


def run(args):
    started = time.perf_counter()
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        raise ValueError('Declare distinct policy seeds in [0, 2**32)')
    if not args.controls or len(set(args.controls)) != len(args.controls):
        raise ValueError('Declare distinct controls')
    output = Path(args.out_dir)
    if output.exists():
        raise FileExistsError('Use a new batch directory; never overwrite results')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    base = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    configs = {name: ablation_config(base, name) for name in args.controls}
    predictor = routing._predictor_path(base['world_model_checkpoint'], args.dataset)
    hashes = {str(path): sha256(path) for path in (Path(args.config),Path(args.dataset),predictor)}
    diagnostics = []
    references = _references(Path(args.reference_root), base, args.seeds,
        hashes[str(Path(args.dataset))], hashes[str(predictor)], diagnostics=diagnostics)
    missing = sorted(set(args.seeds)-{row['seed'] for row in references})
    if missing or any(not row['quality_pass'] for row in references):
        raise ValueError('Missing or unqualified complete-method reference seeds: '+repr(missing))
    for row in references:
        metrics_path = Path(row['source_metrics'])
        for path in (metrics_path,metrics_path.parent/'best.pt',metrics_path.parent.parent/'summary.json'):
            hashes[str(path)] = sha256(path)
    output.mkdir(parents=True)
    report = dict(protocol=PROTOCOL, device=args.device, seeds=args.seeds,
        controls=args.controls, inputs=hashes, results=references, reference_diagnostics=diagnostics,
        expected_job_count=len(args.controls)*len(args.seeds),integrity_ok=True,
        caveats=['Development logical-node replay, not an independent routing test.',
                 'Seeds vary the routing policy only; the predictor is frozen.',
                 'No-credit-spending keeps the ledger feature width and zero-drop evaluation.',
                 'Each remaining TRAIN calibration uses the same declared grid; no validation retuning.',
                 'Quality failures and errors are retained; no superiority claim is automatic.'])
    _save_checked(output,report,hashes)
    for name, cfg in configs.items():
        config_path = output/(name+'.yaml')
        config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        hashes[str(config_path)] = sha256(config_path)
        for seed in args.seeds:
            job = f'{name}_seed{seed}'
            print('Starting '+job+'; live log: '+str(output/(job+'.log')),flush=True)
            _save_checked(output,report,hashes)
            with (output/(job+'.log')).open('w',encoding='utf-8') as log:
                try:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        result = run_verified(config_path,args.dataset,args.device,seed,output/job)
                    values = result['validation']
                    row = dict(method=name,seed=seed,
                        status='completed' if result['quality_pass'] else 'quality_failed',
                        quality_pass=result['quality_pass'],joint=values['joint_satisfaction_rate'],
                        quality=values.get('quality_success_rate'),mean_latency_s=values['mean_latency_s'],
                        p95_latency_s=values['p95_latency_s'],probes=values['successful_probes'],
                        per_task_quality=result['quality_constraint']['per_task'],
                        frozen_decisions_match=result['frozen_decisions_match'],
                        initialization_metrics_match=result['initialization_metrics_match'],
                        source_metrics=result['source_metrics'])
                except Exception as error:
                    traceback.print_exc(file=log)
                    row = dict(method=name,seed=seed,status='error',quality_pass=False,
                        error_type=type(error).__name__,error=str(error),log=str(output/(job+'.log')))
            report['results'].append(row)
            report['elapsed_s'] = time.perf_counter()-started
            _save_checked(output,report,hashes)
            print(json.dumps(row),flush=True)
    report['elapsed_s'] = time.perf_counter()-started
    _save_checked(output,report,hashes)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/multinode_routing_predicted_budget.yaml')
    parser.add_argument('--dataset',default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--reference-root',default='runs/routing')
    parser.add_argument('--seeds',nargs='+',type=int,default=[2026,2027,2028])
    parser.add_argument('--controls',nargs='+',choices=list(CHANGES),default=list(CHANGES))
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--out-dir',required=True)
    return parser


if __name__ == '__main__':
    arguments = build_parser().parse_args()
    result = run(arguments)
    print('Summary: '+str(Path(arguments.out_dir)/'summary.csv'))
    print('Details: '+str(Path(arguments.out_dir)/'summary.json'))
    raise SystemExit(0 if result['all_qualified'] else 3)
