"""Locked CPU signal experiment over existing raw probes and TRAIN outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .alignment import file_hash, restore_inputs, training_view
from .probe_risk import NumericRisk, oof_risk, raw_statistics, select_cutoff, PROTOCOL
from .quality import pack_requests, REQUEST_COLUMNS
from .semantic import semantic_rows
from .session import MultiNodeSession, digest


def observable_bank(data, predictor, keys, probes):
    required = ['dataset','split','request_id','probe_prefix','protocol_hash',
        'mean_normalized_entropy','mean_confidence','output_tokens','probe_latency_ms']
    if (any(name not in probes for name in required)
            or probes.duplicated(['dataset','split','request_id']).any()
            or set(probes['split']) != {'train'} or probes.protocol_hash.nunique() != 1):
        raise ValueError('Unique bound raw TRAIN probe features required')
    lookup = {(row['dataset'],row['request_id']): row for row in probes.to_dict('records')}
    contexts, public = {}, set()
    for ep in data['episodes']['train']:
        session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        for index, key in enumerate(zip(ep['datasets'],ep['request_ids'])):
            if key not in keys:
                continue
            if key not in lookup:
                raise ValueError('Raw probe features missing for a development request')
            raw = lookup[key]
            if not np.isclose(float(ep['probe_latency_s'][index]), raw['probe_latency_ms']/1000., atol=1e-6):
                raise ValueError('Raw probe/replay measured-cost mismatch')
            compressed = ep['context'][index,list(REQUEST_COLUMNS)].numpy().astype(float).copy()
            probabilities = ep['stage2_probabilities'][index].numpy().astype(float)
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or not np.isclose(probabilities.sum(),1.,atol=1e-5)):
                raise ValueError('Cached post-probe difficulty probabilities invalid')
            compressed[3:] = probabilities
            value = np.concatenate((compressed,raw_statistics(raw)))
            if key in contexts and not np.array_equal(contexts[key],value):
                raise ValueError('Repeated request has conflicting observable features')
            contexts[key] = value
            if not session.private[index]:
                public.add(key)
    ordered = sorted(keys)
    if set(contexts) != set(keys):
        raise ValueError('Observable bank does not cover locked development keys')
    vectors = semantic_rows(predictor.semantic_bank,ordered,'train').numpy().astype(float)
    context = np.stack([contexts[key] for key in ordered])
    compressed = np.concatenate((context[:,:8],vectors),axis=1)
    raw = np.concatenate((compressed,context[:,8:]),axis=1)
    if not np.isfinite(raw).all():
        raise ValueError('Observable feature bank is not finite')
    return dict(keys=ordered,public=public,compressed=compressed,raw=raw,
        protocol_hash=str(probes.protocol_hash.iloc[0]))


def metrics(probabilities, targets, keys):
    from sklearn.metrics import roc_auc_score

    results = {}
    for task in ('all','gsm8k','mbpp'):
        chosen = np.ones(len(keys),dtype=bool) if task == 'all' else np.array([k[0] == task for k in keys])
        p, y = probabilities[chosen], targets[chosen]
        truth = (y == 0).astype(float)
        results[task] = dict(requests=len(y), loss_events=int(truth.sum()),
            loss_brier=float(np.mean((p[:,0]-truth)**2)),
            loss_auc=float(roc_auc_score(truth,p[:,0])) if 0 < truth.sum() < len(y) else None,
            gains=int((y == 2).sum()))
    return results


def signal(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    began = time.perf_counter()
    torch.set_num_threads(4)
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=4)
    data, restored, bundle = restore_inputs(root,'cpu')
    plan_path = root/'analysis/relative_quality_calibration_20261026_v1/development_run_03/locked_plan.json'
    if file_hash(plan_path) != bundle['locked_plan_sha256']:
        raise ValueError('Locked nested TRAIN plan changed')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    keys, reserved = set(map(tuple,plan['keys'])), set(map(tuple,plan['reserved_keys']))
    if len(keys) != 1123 or len(reserved) != 280 or keys & reserved:
        raise ValueError('Development/reserved key partition changed')
    probe_path = root/'artifacts/difficulty/probes/train.parquet'
    expected_probe = restored['predictor'].semantic_bank['cache_signatures']['train']['inputs'][1]
    if file_hash(probe_path) != expected_probe:
        raise ValueError('Raw probe source is not the frozen-cache source')
    bank = observable_bank(data,restored['predictor'],keys,pd.read_parquet(probe_path))
    key_index = {key:i for i,key in enumerate(bank['keys'])}
    lock = dict(protocol=PROTOCOL, observable_features='compressed difficulty/prompt vs plus raw probe',
        raw_probe_sha256=expected_probe, raw_protocol_hash=bank['protocol_hash'],
        source_plan_sha256=file_hash(plan_path), original_reserved_scored=False,
        logistic_C=.1, max_iter=500, classes=['loss','equal','gain'],
        cutoff_grid=[-.10,-.05,-.02,0.,.02,.05,.10],
        minimum_support=20, minimum_inner_support=5,
        selection='nonnegative quality difference in every inner TRAIN holdout',
        code_sha256=file_hash(__file__))
    (output/'protocol.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    reports, oof_rows = [], []
    for fold in plan['folds']:
        number = fold['number']
        training = {tuple(plan['keys'][i]) for i in fold['training']}
        packed = pack_requests(training_view(data,training,keys-training | reserved))
        ordered = packed['keys']; local = {key:i for i,key in enumerate(ordered)}
        global_ids = [key_index[key] for key in ordered]
        targets = (packed['targets'][:,2]-packed['targets'][:,3]).numpy().astype(int)+1
        nested = [dict(refit=[local[tuple(plan['keys'][i])] for i in item['refit']],
            holdout=[local[tuple(plan['keys'][i])] for i in item['holdout']]) for item in fold['inner']]
        public = np.array([key in bank['public'] for key in ordered])
        public_keys = [key for key,selected in zip(ordered,public) if selected]
        for variant in ('compressed','raw'):
            x = bank[variant][global_ids]
            probabilities, inner_ids = oof_risk(x,targets,nested)
            score = probabilities[:,2]-probabilities[:,0]
            selections = {task:select_cutoff(score[public],targets[public]-1,
                inner_ids[public],public_keys,training,task) for task in ('gsm8k','mbpp')}
            head = NumericRisk.fit(x,targets)
            artifact = dict(protocol=PROTOCOL,fold=number,variant=variant,
                training_keys_sha256=digest(sorted(training)), head=head.state(),
                selections=selections, source_protocol=lock)
            destination = output/f'fold_{number}_{variant}.json'
            destination.write_text(json.dumps(artifact,indent=2),encoding='utf-8')
            report = dict(fold=number,variant=variant,train_requests=len(training),
                public_train_requests=int(public.sum()),
                oof_metrics=metrics(probabilities[public],targets[public],public_keys),
                selections=selections,model_sha256=file_hash(destination))
            reports.append(report)
            for key,p,inner,label in zip(ordered,probabilities,inner_ids,targets):
                oof_rows.append(dict(fold=number,variant=variant,task=key[0],request=key[1],
                    inner_fold=int(inner),public=key in bank['public'],label=int(label),
                    loss=float(p[0]),equal=float(p[1]),gain=float(p[2])))
            print(json.dumps(report),flush=True)
    supported = sum(value['cutoff'] is not None for report in reports
                    for value in report['selections'].values())
    summary = dict(protocol=lock,folds=reports,supported_task_fold_gates=supported,
        original_reserved_scored=False,outer_e_scored=False,
        elapsed_s=time.perf_counter()-began,gpu_training_ready=False,
        next_action='costed TRAIN replay required' if supported else 'No stable TRAIN-OOF gate; stop before routing/GPU')
    pd.DataFrame(oof_rows).to_parquet(output/'train_oof_predictions.parquet',index=False)
    (output/'signal_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--out-dir',required=True)
    args = parser.parse_args()
    signal(args.root,args.out_dir)
