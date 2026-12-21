"""Costed TRAIN gate and one locked outer-E replay of probe-risk heads."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .alignment import (CONTROL, file_hash, filter_episode, reference_rollout,
    restore_inputs, training_view)
from .alignment_report import paired_interval
from .probe_risk import NumericRisk, PROTOCOL
from .probe_risk_experiment import observable_bank
from .probe_risk_runtime import PostProbeRisk, risk_rollout
from .session import digest


def quality_deltas(chosen, reference):
    fields = ('episode','step','task','request')
    if len(chosen) != len(reference) or any(
            tuple(left[k] for k in fields) != tuple(right[k] for k in fields)
            for left,right in zip(chosen,reference)):
        raise ValueError('TRAIN policy/reference streams do not match')
    return {task:float(sum(c['quality']-r['quality'] for c,r in zip(chosen,reference)
        if c['task'] == task)) for task in ('gsm8k','mbpp')}


def summary(rows):
    frame = pd.DataFrame(rows)
    return dict(occurrences=len(frame),unique_requests=len(frame[['task','request']].drop_duplicates()),
        quality=float(frame.quality.mean()),joint=float(frame.joint_satisfied.mean()),
        mean_latency_s=float(frame.latency_s.mean()),p95_latency_s=float(frame.latency_s.quantile(.95)),
        probes=int(frame.used_probe.sum()),probe_service_s=float(frame.probe_s.sum()),
        mean_decision_compute_ms=float(frame.decision_compute_ms.mean()) if 'decision_compute_ms' in frame else None,
        switches_from_reference=int(frame.switched_from_reference.sum()) if 'switched_from_reference' in frame else 0)


def run(root, signal_dir, output):
    root, signal_dir, output = map(lambda p:Path(p).resolve(),(root,signal_dir,output))
    output.mkdir(parents=True,exist_ok=False)
    began = time.perf_counter(); torch.set_num_threads(4)
    data, restored, bundle = restore_inputs(root,'cpu')
    signal = json.loads((signal_dir/'signal_summary.json').read_text(encoding='utf-8'))
    plan_path = root/'analysis/relative_quality_calibration_20261026_v1/development_run_03/locked_plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if (file_hash(plan_path) != signal['protocol']['source_plan_sha256']
            or file_hash(plan_path) != bundle['locked_plan_sha256']):
        raise ValueError('Signal/locked plan binding mismatch')
    keys, reserved = set(map(tuple,plan['keys'])),set(map(tuple,plan['reserved_keys']))
    if len(keys) != 1123 or len(reserved) != 280 or keys & reserved:
        raise ValueError('Development/reserved partition changed')
    probes_path = root/'artifacts/difficulty/probes/train.parquet'
    if file_hash(probes_path) != signal['protocol']['raw_probe_sha256']:
        raise ValueError('Signal raw-probe source changed')
    bank = observable_bank(data,restored['predictor'],keys,pd.read_parquet(probes_path))
    assignment = dict(zip(map(tuple,bundle['keys']),bundle['assignment']))
    if set(assignment) != keys:
        raise ValueError('Outer fold assignment/key mismatch')
    lock = dict(protocol=PROTOCOL,signal_summary_sha256=file_hash(signal_dir/'signal_summary.json'),
        code_sha256=file_hash(__file__),runtime_sha256=file_hash(Path(__file__).with_name('probe_risk_runtime.py')),
        train_acceptance='per-task zero-drop and strictly positive joint gain after probe costs',
        trigger='RSSM predicted latency saving exceeds existing probe bound',
        original_reserved_scored=False,quality='strict all-tests-pass success',
        runtime_cost='fixed decision proxy plus measured probe service and simulated queue',
        limitations=['historically exposed upstream models','repeatedly inspected development data',
            'logical-node FIFO replay','CPU controller runtime measured but excluded from service clock'])
    (output/'protocol.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    episodes, positions = [], []
    for number, original in enumerate(data['episodes']['train']):
        ep, selected = filter_episode(original,keys)
        if selected:
            ep['_source_episode'] = number
            episodes.append(ep); positions.append(selected)
    reference = reference_rollout(data,episodes)
    for row in reference:
        row.update(task=row['dataset'],request=row['request_id'],
            source_episode=episodes[row['episode']]['_source_episode'],
            source_cursor=positions[row['episode']][row['step']])
    scored = {variant:[] for variant in ('compressed','raw')}; reports=[]
    for fold in range(3):
        training = {key for key in keys if assignment[key] != fold}
        view = training_view(data,training,keys-training | reserved)
        train_reference = reference_rollout(view,view['episodes']['train'])
        for row in train_reference:
            row.update(task=row['dataset'],request=row['request_id'])
        for variant in ('compressed','raw'):
            source = signal_dir/f'fold_{fold}_{variant}.json'
            expected = [item for item in signal['folds'] if item['fold'] == fold and item['variant'] == variant]
            if len(expected) != 1 or file_hash(source) != expected[0]['model_sha256']:
                raise ValueError('Signal model artifact binding mismatch')
            artifact = json.loads(source.read_text(encoding='utf-8'))
            if (artifact['protocol'] != PROTOCOL or artifact['fold'] != fold or artifact['variant'] != variant
                    or artifact['training_keys_sha256'] != digest(sorted(training))
                    or artifact['source_protocol'] != signal['protocol']):
                raise ValueError('Signal model TRAIN/protocol binding mismatch')
            head = NumericRisk.from_state(artifact['head'])
            scorer = PostProbeRisk(bank,head,variant)
            cutoffs = {task:value['cutoff'] for task,value in artifact['selections'].items()}
            phase_started = time.perf_counter()
            train_rows = risk_rollout(view,view['episodes']['train'],restored['predictor'],scorer,cutoffs)
            delta = quality_deltas(train_rows,train_reference)
            joint_delta = float(sum(c['joint_satisfied']-r['joint_satisfied']
                for c,r in zip(train_rows,train_reference)))
            accepted = min(delta.values()) >= 0 and joint_delta > 0
            pd.DataFrame(train_rows).to_parquet(output/f'fold_{fold}_{variant}_train.parquet',index=False)
            if accepted:
                rows = risk_rollout(data,episodes,restored['predictor'],scorer,cutoffs)
                selected = []
                for row in rows:
                    row.update(source_episode=episodes[row['episode']]['_source_episode'],
                        source_cursor=positions[row['episode']][row['step']],fold=fold,
                        policy_execution='costed_probe_risk')
                    if assignment[(row['task'],row['request'])] == fold:
                        selected.append(row)
            else:
                selected = [dict(row,fold=fold,policy_execution='TRAIN_rejected_reference_fallback',
                    switched_from_reference=False) for row in reference
                    if assignment[(row['task'],row['request'])] == fold]
            scored[variant].extend(selected)
            report = dict(fold=fold,variant=variant,cutoffs=cutoffs,
                train_quality_deltas=delta,train_joint_delta=joint_delta,
                train=summary(train_rows),train_accepted=accepted,
                status='costed_probe_risk' if accepted else 'TRAIN_rejected_reference_fallback',
                evaluated_occurrences=len(selected),elapsed_s=time.perf_counter()-phase_started)
            reports.append(report); print(json.dumps(report),flush=True)
    reference_frame = pd.DataFrame(reference)
    if file_hash(root/CONTROL[0]) != CONTROL[1]:
        raise ValueError('Frozen old-actor control changed')
    old = pd.read_parquet(root/CONTROL[0])
    results={}
    for variant, rows in scored.items():
        chosen = pd.DataFrame(rows)
        if len(chosen) != len(reference_frame):
            raise ValueError('Incomplete outer evaluation stream')
        quality = {task:paired_interval(chosen.loc[chosen.task == task],
            reference_frame.loc[reference_frame.task == task],'quality') for task in ('gsm8k','mbpp')}
        joint = paired_interval(chosen,reference_frame,'joint_satisfied')
        old_joint = paired_interval(chosen,old,'joint_satisfied')
        adaptive = sum(item['train_accepted'] for item in reports if item['variant'] == variant)
        result = dict(metrics=summary(rows),per_task_quality_deltas=quality,
            joint_vs_reference=joint,joint_vs_old_actor=old_joint,
            adaptive_folds=adaptive,reference_fallback_folds=3-adaptive,
            point_quality_pass=all(value['sum'] >= 0 for value in quality.values()),
            uncertainty_quality_pass=all(value['ci95'][0] >= 0 for value in quality.values()))
        result['qualified'] = bool(adaptive and result['point_quality_pass']
            and result['uncertainty_quality_pass'] and joint['ci95'][0] > 0 and old_joint['ci95'][0] > 0)
        results[variant]=result
        chosen.to_parquet(output/f'{variant}_evaluation.parquet',index=False)
    result = dict(protocol=lock,folds=reports,results=results,reference=summary(reference),
        elapsed_s=time.perf_counter()-began,gpu_training_ready=False,
        qualified=results['raw']['qualified'],original_reserved_scored=False,
        interpretation='Frozen RSSM plus paired probe-risk diagnostic; GRPO not retrained')
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--signal-dir',required=True)
    parser.add_argument('--out-dir',required=True)
    args=parser.parse_args()
    run(args.root,args.signal_dir,args.out_dir)
