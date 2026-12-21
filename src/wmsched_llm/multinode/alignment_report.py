"""Paired development report; does not fit or select a policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .alignment import file_hash

CONTROL_SHA256 = '040e172339a897b2a42b6da07fd9e0cbcdf5ec9fb0dc61a3a002f8f8ed7101b2'


def paired_interval(left, right, value):
    keys = ['task', 'request', 'source_episode', 'source_cursor']
    joined = left[keys+[value]].merge(right[keys+[value]], on=keys, how='outer',
        validate='one_to_one', indicator=True, suffixes=('_left', '_right'))
    if not joined['_merge'].eq('both').all():
        raise ValueError('Cannot compare incomplete or mismatched request streams')
    joined['delta'] = joined[value+'_left'].astype(float)-joined[value+'_right'].astype(float)
    grouped = joined.groupby(['task', 'request'], sort=True).delta.agg(['sum', 'count'])
    sample = np.random.default_rng(20261060).integers(0, len(grouped), size=(2000, len(grouped)))
    means = grouped['sum'].to_numpy()[sample].sum(1)/grouped['count'].to_numpy()[sample].sum(1)
    return dict(sum=float(joined.delta.sum()), mean=float(joined.delta.mean()),
        ci95=np.quantile(means, [.025, .975]).tolist(),
        interpretation='request-cluster bootstrap conditional on fitted policies and realized queues')


def report(run_dir, control_path):
    run_dir, control_path = Path(run_dir), Path(control_path)
    if file_hash(control_path) != CONTROL_SHA256:
        raise ValueError('Frozen old-actor control hash mismatch')
    summary = json.loads((run_dir/'summary.json').read_text(encoding='utf-8'))
    if not summary['complete']:
        return dict(qualified=False, reason='Incomplete TRAIN-qualified folds', summary=summary)
    rows = pd.read_parquet(run_dir/'decisions.parquet')
    control = pd.read_parquet(control_path)
    key_fields = ['task', 'request', 'source_episode', 'source_cursor']
    if control.duplicated(key_fields).any() or len(control) != 3229 or control.method.unique().tolist() != ['identity']:
        raise ValueError('Expected the immutable old-actor identity-head control')
    results = {}
    for method in ('aligned_teacher', 'aligned_grpo'):
        chosen = rows.loc[rows.method == method]
        reference = rows.loc[rows.method == 'reference_no_probe']
        task_differences = {task: paired_interval(chosen.loc[chosen.task == task],
            reference.loc[reference.task == task], 'selected_correct') for task in ('gsm8k', 'mbpp')}
        vs_control = paired_interval(chosen, control, 'joint_satisfied')
        vs_reference = paired_interval(chosen, reference, 'joint_satisfied')
        point_quality = all(item['sum'] >= 0 for item in task_differences.values())
        robust_quality = all(item['ci95'][0] >= 0 for item in task_differences.values())
        results[method] = dict(task_differences=task_differences, joint_vs_old_actor=vs_control,
            joint_vs_no_probe_reference=vs_reference, point_quality_pass=point_quality,
            uncertainty_quality_pass=robust_quality,
            qualified=point_quality and robust_quality and vs_control['ci95'][0] > 0
                and vs_reference['ci95'][0] > 0)
    return dict(protocol='paired_alignment_development_v1', results=results,
        qualified=results['aligned_grpo']['qualified'], control_sha256=file_hash(control_path),
        outer_reserved_scored=False,
        limitations=['historically exposed upstream weights', 'one seed',
            'conditional queue bootstrap, not refit uncertainty', 'not a paper SOTA claim'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--control', required=True)
    args = parser.parse_args()
    result = report(args.run_dir, args.control)
    path = Path(args.run_dir)/'paired_report.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
