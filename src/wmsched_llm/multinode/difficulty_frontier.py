"""TRAIN-selected Stage-1 easy gate; diagnostic comparator, not a learned policy."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import pandas as pd
import torch

from .alignment import filter_episode, restore_inputs, training_view
from .alignment_report import paired_interval
from .session import MultiNodeSession


THRESHOLDS = (.2, .4, .6, .7, .8)
MIN_REQUESTS = 20
CANDIDATE = 2


def choose_action(task, easy_probability, allowed, reference, thresholds):
    threshold = thresholds.get(task)
    if (threshold is not None and math.isfinite(float(easy_probability))
            and float(easy_probability) >= threshold and bool(allowed[CANDIDATE])
            and reference != CANDIDATE):
        return CANDIDATE
    return reference


def choose_threshold(rows, task, training_keys):
    training_keys = set(training_keys)
    if any((row['task'], row['request']) not in training_keys for row in rows):
        raise ValueError('Only outer-fold TRAIN opportunities may select a threshold')
    best = dict(threshold=None, eligible_occurrences=0, distinct_requests=0,
        strict_quality_delta=0.)
    for threshold in THRESHOLDS:
        chosen = [row for row in rows if row['task'] == task and row['eligible']
            and row['easy_probability'] >= threshold]
        distinct = len({row['request'] for row in chosen})
        delta = sum(row['delta'] for row in chosen)
        if (distinct >= MIN_REQUESTS and delta >= -1e-12
                and len(chosen) > best['eligible_occurrences']):
            best = dict(threshold=threshold, eligible_occurrences=len(chosen),
                distinct_requests=distinct, strict_quality_delta=float(delta))
    return best


def rollout(data, episodes, thresholds):
    rows = []
    for episode_id, episode in enumerate(episodes):
        session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        while not session.env.done:
            cursor = session.env.cursor
            task, request = episode['datasets'][cursor], episode['request_ids'][cursor]
            easy = float(episode['context'][cursor, 12])
            if not math.isfinite(easy) or not 0 <= easy <= 1:
                raise ValueError('Frozen Stage-1 easy probability is invalid')
            gate = session.begin_decision(enable_probe=False)
            allowed = session.mask()
            prior = torch.tensor(data['quality_baseline'][task])
            reference = int(prior.masked_fill(~allowed, -torch.inf).argmax())
            candidate_allowed = bool(allowed[CANDIDATE]) and reference != CANDIDATE
            action = choose_action(task, easy, allowed, reference, thresholds)
            row = session.step(action)
            row.update(gate, episode=episode_id, task=task, request=request,
                easy_probability=easy, reference_action=reference,
                candidate_allowed=candidate_allowed,
                switched_from_reference=action != reference)
            rows.append(row)
        if hasattr(session.env, 'drain'):
            session.env.drain()
    return rows


def opportunities(data, episodes, reference_rows, training_keys):
    if data['actions'][CANDIDATE]['registry_index'] != 5:
        raise ValueError('Expected the immutable 4B action at index 2')
    result = []
    for row in reference_rows:
        key = (row['task'], row['request'])
        if key not in training_keys:
            raise ValueError('Heldout request entered TRAIN threshold fitting')
        ep, cursor = episodes[row['episode']], row['step']
        if row['candidate_allowed']:
            score = float(ep['quality'][cursor, 5])
            candidate_correct = float(score >= 1-1e-9)
            result.append(dict(task=row['task'], request=row['request'],
                easy_probability=row['easy_probability'], eligible=True,
                delta=candidate_correct-row['quality']))
    return result


def add_occurrence_keys(frame, episodes, positions):
    for row in frame:
        ep = episodes[row['episode']]
        row['source_episode'] = ep['_source_episode']
        row['source_cursor'] = positions[row['episode']][row['step']]


def summarize(rows):
    frame = pd.DataFrame(rows)
    return dict(occurrences=len(frame), quality=float(frame.quality.mean()),
        joint=float(frame.joint_satisfied.mean()),
        mean_latency_s=float(frame.latency_s.mean()),
        p95_latency_s=float(frame.latency_s.quantile(.95)),
        candidate_4b_choices=int(frame.joint_action.eq(CANDIDATE).sum()),
        switches_from_reference=int(frame.switched_from_reference.sum()))


def run(root, output):
    started = time.perf_counter()
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    data, _, bundle = restore_inputs(root, 'cpu')
    plan_path = root/'analysis/relative_quality_calibration_20261026_v1/development_run_03/locked_plan.json'
    from .alignment import file_hash

    if file_hash(plan_path) != bundle['locked_plan_sha256']:
        raise ValueError('Locked split plan changed')
    locked = json.loads(plan_path.read_text(encoding='utf-8'))
    keys = set(map(tuple, locked['keys']))
    reserved = set(map(tuple, locked['reserved_keys']))
    if len(keys) != 1123 or len(reserved) != 280 or keys & reserved:
        raise ValueError('Development/reserved partition changed')
    if len(data['actions']) != 5 or data['actions'][CANDIDATE]['registry_index'] != 5:
        raise ValueError('Unexpected frozen candidate catalog')
    protocol = dict(method='train_selected_stage1_easy_gate_diagnostic_v1',
        thresholds=THRESHOLDS, min_distinct_train_requests=MIN_REQUESTS,
        candidate_action=CANDIDATE, development_requests=len(keys),
        reserved_requests=len(reserved), reserved_scored=False,
        replay_sha256=file_hash(root/'artifacts/multinode/stage1_v1/replay.pt'),
        plan_sha256=file_hash(plan_path), selection='outer TRAIN only',
        measurement='outer E only, complete independent queues')
    (output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    episodes, positions = [], []
    for index, original in enumerate(data['episodes']['train']):
        ep, selected = filter_episode(original, keys)
        if selected:
            ep['_source_episode'] = index
            episodes.append(ep)
            positions.append(selected)
    reference = rollout(data, episodes, {'gsm8k': None, 'mbpp': None})
    add_occurrence_keys(reference, episodes, positions)
    assignment = dict(zip(map(tuple, bundle['keys']), bundle['assignment']))
    if set(assignment) != keys:
        raise ValueError('Crossfit assignments do not cover locked development keys')
    scored, fold_reports = [], []
    for fold in range(3):
        training_keys = {key for key in keys if assignment[key] != fold}
        training = training_view(data, training_keys, keys-training_keys | reserved)
        train_episodes = training['episodes']['train']
        train_reference = rollout(training, train_episodes, {'gsm8k': None, 'mbpp': None})
        train_opportunities = opportunities(training, train_episodes, train_reference, training_keys)
        thresholds = {task: choose_threshold(train_opportunities, task, training_keys)
                      for task in ('gsm8k', 'mbpp')}
        selected = {task: row['threshold'] for task, row in thresholds.items()}
        train_chosen = rollout(training, train_episodes, selected)
        train_deltas = {task: sum(c['quality']-r['quality']
            for c, r in zip(train_chosen, train_reference) if c['task'] == task)
            for task in selected}
        if any(value < -1e-12 for value in train_deltas.values()):
            selected = {task: None for task in selected}
            train_deltas = {task: 0. for task in selected}
        chosen = rollout(data, episodes, selected)
        add_occurrence_keys(chosen, episodes, positions)
        own = [dict(row, fold=fold) for row in chosen
               if assignment[(row['task'], row['request'])] == fold]
        scored.extend(own)
        fold_reports.append(dict(fold=fold, train_requests=len(training_keys),
            selected_thresholds=selected, train_opportunities=thresholds,
            train_quality_deltas=train_deltas,
            evaluation_occurrences=len(own)))
        print(json.dumps(fold_reports[-1]), flush=True)
    chosen_frame, reference_frame = pd.DataFrame(scored), pd.DataFrame(reference)
    # Every development occurrence has exactly one outer-fold evaluation.
    if (len(chosen_frame) != len(reference_frame) or
            chosen_frame.duplicated(['task','request','source_episode','source_cursor']).any()):
        raise ValueError('Incomplete or duplicate outer-fold decisions')
    quality = {task: paired_interval(chosen_frame.loc[chosen_frame.task == task],
        reference_frame.loc[reference_frame.task == task], 'quality')
        for task in ('gsm8k', 'mbpp')}
    joint = paired_interval(chosen_frame, reference_frame, 'joint_satisfied')
    result = dict(protocol=protocol, folds=fold_reports, candidate=summarize(scored),
        reference=summarize(reference), per_task_quality_deltas=quality,
        joint_delta=joint, quality_point_pass=all(x['sum'] >= 0 for x in quality.values()),
        quality_uncertainty_pass=all(x['ci95'][0] >= 0 for x in quality.values()),
        joint_improvement_supported=joint['ci95'][0] > 0,
        elapsed_s=time.perf_counter()-started,
        gpu_training_ready=False,
        interpretation='Diagnostic Stage-1 threshold baseline; not a world-model or GRPO result')
    result['qualified_for_followup'] = bool(result['quality_point_pass']
        and result['quality_uncertainty_pass'] and result['joint_improvement_supported'])
    pd.DataFrame(scored).to_parquet(output/'evaluation_decisions.parquet', index=False)
    (output/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    run(args.root, args.out_dir)
