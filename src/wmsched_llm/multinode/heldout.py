"""Frozen routing-held-out evaluation; never train or calibrate on test requests."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path, PurePosixPath
import stat
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from .heldout_inputs import (DATASET, audited_arrival_windows, build_test_episodes,
                             test_requests, verify_bundle)
from .heldout_policy import extend_test_semantics, restore_policy
from .routing import rollout, routing_metrics
from .session import MultiNodeSession
from ..world_model.replay import sha256


METHODS = ('rssm', 'mlp_capacity', 'rssm_reset', 'no_credit_spending', 'no_probe', 'no_latency_risk')
PROTOCOL = 'frozen_routing_heldout_v1'


def compare_validation(rows, golden):
    current = pd.DataFrame(rows)
    if len(current) != len(golden):
        raise ValueError('Original validation reproduction has a different record count')
    for name in ('episode', 'step', 'dataset', 'request_id', 'joint_action', 'node_id',
                 'used_probe', 'probe_attempted', 'quality', 'joint_satisfied'):
        if not current[name].reset_index(drop=True).equals(golden[name].reset_index(drop=True)):
            raise ValueError('Original validation decisions do not reproduce: ' + name)
    delta = float(np.max(np.abs(current.latency_s.to_numpy() - golden.latency_s.to_numpy())))
    if delta > 1e-6:
        raise ValueError('Original validation latency does not reproduce')
    return dict(decisions_match=True, records=len(current), maximum_latency_difference_s=delta,
                controller_runtime_excluded_from_equality=True)


def quality_reference(data, episodes):
    counts, correct = Counter(), Counter()
    for episode in episodes:
        session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        while not session.env.done:
            task = episode['datasets'][session.env.cursor]
            prior = torch.tensor(data['quality_baseline'][task])
            action = int(prior.masked_fill(~session.mask(), -torch.inf).argmax())
            row = session.step(action)
            counts[task] += 1
            correct[task] += int(row['quality'])
    return {task: dict(samples=counts[task], correct=correct[task]) for task in sorted(counts)}


def quality_report(rows, reference):
    groups = {task: [] for task in reference}
    for row in rows:
        if row['dataset'] not in groups or row['quality'] not in (0., 1.):
            raise ValueError('Strict task quality requires known tasks and binary success')
        groups[row['dataset']].append(row['quality'])
    report = {}
    for task, values in groups.items():
        anchor = reference[task]
        if not values or len(values) != anchor['samples']:
            raise ValueError('Reference and policy must cover exactly the same task requests')
        correct = int(sum(values))
        report[task] = dict(samples=len(values), correct=correct, reference_correct=anchor['correct'],
            quality=correct / len(values), target=anchor['correct'] / len(values),
            correct_difference=correct - anchor['correct'], satisfied=correct >= anchor['correct'])
    return dict(protocol='train_selected_quality_first_same_stream_zero_decline_v1',
                per_task=report, satisfied=all(v['satisfied'] for v in report.values()))


def extract_bundle(source, destination):
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate ZIP entries')
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if (name.is_absolute() or '..' in name.parts or ':' in str(name) or '\\' in str(name)
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError('Unsafe ZIP member')
            target = destination.joinpath(*name.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('ZIP path escapes destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.is_dir():
                target.mkdir(exist_ok=True)
            else:
                with target.open('xb') as handle, archive.open(item) as incoming:
                    for block in iter(lambda: incoming.read(1024 * 1024), b''):
                        handle.write(block)
    return destination / 'frozen_routing_test_bundle'


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def evaluate(args):
    started = time.perf_counter()
    output = Path(args.out_dir).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; previous results are never overwritten')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no training is needed, CPU is supported')
    output.mkdir(parents=True)
    if args.bundle_zip:
        bundle = extract_bundle(args.bundle_zip, output / 'inputs')
    else:
        bundle = Path(args.bundle_dir).resolve()
    root, manifest = verify_bundle(bundle)
    torch.set_num_threads(1)
    data = torch.load(root / DATASET, map_location='cpu', weights_only=True)
    requests, outcomes, semantics = test_requests(root, data)
    timestamps, windows, service_s, source_cfg, arrivals = audited_arrival_windows(root, math.ceil(len(requests) / 32), 2026)
    episodes, workload = build_test_episodes(data, requests, outcomes, windows=windows,
        timestamps=timestamps, service_s=service_s, length=32,
        loads=tuple(source_cfg['offered_load_levels']), deadline_s=float(source_cfg['deadline_s']), seed=2026)
    if args.smoke:
        episodes = episodes[:2]
    write_json(output / 'workload.json', dict(workload, arrival_provenance=arrivals, smoke=args.smoke))
    torch.save(dict(episodes=episodes, semantics=semantics, original_dataset_sha256=sha256(root / DATASET)),
               output / 'test_workload.pt')
    print('Prepared frozen workload: ' + json.dumps(dict(requests=len(requests), episodes=len(episodes),
        rows=sum(len(ep['context']) for ep in episodes), device=args.device, smoke=args.smoke)), flush=True)
    reference = quality_reference(data, episodes)
    write_json(output / 'quality_reference.json', dict(selection_split='train', measurement_split='test',
        target_policy='frozen_training_priors_argmax_with_authorization', per_task=reference,
        use='reporting_only_never_an_actor_input_or_threshold_fit'))
    results, predictors = [], {}
    selected = [p for p in manifest['policies'] if p['method'] in args.methods and p['seed'] in args.seeds]
    for policy in selected:
        job_started = time.perf_counter()
        label = policy['method'] + '_seed' + str(policy['seed'])
        job = output / label
        job.mkdir()
        print('Starting ' + label + ': restore frozen state and reproduce original validation', flush=True)
        state = restore_policy(root, manifest, data, policy, args.device, predictors)
        config = state['config']
        before_router = copy.deepcopy(state['router'].state_dict())
        before_model = copy.deepcopy(state['predictor'].model.state_dict())
        validation_episodes = data['episodes']['validation'][:1] if args.smoke else data['episodes']['validation']
        validation_rows, _ = rollout(state['router'], data, validation_episodes, state['predictor'],
            state['normalizer'], config, method=config['method'], sampling=False, seed=config['seed'],
            enable_probe=config['enable_probe'], risk_models=state['risk_models'],
            teacher_quality_state=state['teacher_quality_state'])
        golden = pd.read_parquet((root / policy['checkpoint']).parent / 'validation_decisions.parquet')
        if args.smoke:
            golden = golden[golden.episode == 0]
        validation_proof = compare_validation(validation_rows, golden)
        write_json(job / 'original_validation_recheck.json', validation_proof)
        print(label + ': original validation reproduced; evaluating fixed test stream', flush=True)
        predictor = extend_test_semantics(state['predictor'], semantics)
        rows, _ = rollout(state['router'], data, episodes, predictor, state['normalizer'], config,
            method=config['method'], sampling=False, seed=config['seed'], enable_probe=config['enable_probe'],
            risk_models=state['risk_models'], teacher_quality_state=state['teacher_quality_state'])
        for model, before in ((state['router'], before_router), (state['predictor'].model, before_model)):
            if not all(torch.equal(value, model.state_dict()[key]) for key, value in before.items()):
                raise RuntimeError('Frozen weights changed during evaluation')
        metrics = routing_metrics(rows)
        quality = quality_report(rows, reference)
        frame = pd.DataFrame(rows)
        if frame.duplicated(['offered_load', 'dataset', 'request_id']).any():
            raise ValueError('Repeated test request within one load')
        if metrics['requests'] != sum(len(ep['context']) for ep in episodes) or metrics['authorization_violations']:
            raise RuntimeError('Held-out coverage or authorization invariant failed')
        frame.to_parquet(job / 'test_decisions.parquet', index=False)
        per_task = {task: routing_metrics([r for r in rows if r['dataset'] == task])
                    for task in sorted(reference)}
        per_load = {str(load): routing_metrics([r for r in rows if r['offered_load'] == load])
                    for load in sorted(set(frame.offered_load))}
        report = dict(protocol=PROTOCOL, method=policy['method'], seed=policy['seed'],
            mode='smoke' if args.smoke else 'frozen_test', weights_updated=False,
            policy_sha256=policy['checkpoint_sha256'], predictor_sha256=state['predictor'].checkpoint_hash,
            original_binding=state['saved']['binding'], original_validation=validation_proof,
            metrics=metrics, per_task=per_task, per_load=per_load, quality=quality,
            elapsed_s=time.perf_counter() - job_started)
        write_json(job / 'metrics.json', report)
        results.append(dict(method=policy['method'], seed=policy['seed'],
            quality_pass=quality['satisfied'], joint=metrics['joint_satisfaction_rate'],
            quality=metrics['quality_success_rate'], mean_latency_s=metrics['mean_latency_s'],
            p95_latency_s=metrics['p95_latency_s'], probes=metrics['successful_probes'],
            validation_match=True, weights_updated=False, elapsed_s=report['elapsed_s']))
        print(json.dumps(results[-1]), flush=True)
    verify_bundle(bundle)
    complete = len(results) == 18 and not args.smoke
    summary = dict(protocol=PROTOCOL, complete=complete, mode='smoke' if args.smoke else 'frozen_test',
        weights_updated=False, source_dataset_sha256=sha256(root / DATASET), workload=workload,
        results=results, all_quality_qualified=all(r['quality_pass'] for r in results),
        elapsed_s=time.perf_counter() - started,
        caveats=['Logical-node measured-answer replay, not physical edge/cloud deployment.',
                 'Previously inspected difficulty test tasks are not an untouched end-to-end blind test.',
                 'Performance is reported even when a per-task zero-decline constraint fails.',
                 'Controller runtime is measured separately; simulated deadline accounting retains the frozen declared decision cost.',
                 'Ablation and model differences here must not be used to retune this frozen test.'])
    pd.DataFrame(results).to_csv(output / 'summary.csv', index=False)
    write_json(output / 'summary.json', summary)
    print('Finished: ' + str(output / 'summary.json'), flush=True)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bundle-dir')
    source.add_argument('--bundle-zip')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int, choices=(2026, 2027, 2028), default=[2026, 2027, 2028])
    parser.add_argument('--smoke', action='store_true')
    return parser


if __name__ == '__main__':
    evaluate(build_parser().parse_args())
