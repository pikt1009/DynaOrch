"""Scored-outcome replay on one shared device, with explicitly causal inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ..difficulty.probe_model import FEATURE_SCHEMA

STATE_NAMES = ["queue_count", "estimated_work_s", "busy", "profile_memory_fraction",
               "interarrival_s", "recent_arrival_rate_hz", "task_code", "input_tokens_norm",
               "predicted_output_tokens_norm", "deadline_s", "last_completed_latency_s",
               "last_planned_action_norm", *[f"difficulty_probability_{k}" for k in range(5)]]
RESOURCE_NAMES = ["busy", "profile_memory_fraction", "log1p_estimated_work_s"]
KEY = ["dataset", "split", "request_id"]
SCHEMA = "single_device_scored_replay_v1"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def validate_tables(outcomes, profiles, requests, registry):
    columns = KEY + ['instance_key', 'task_score', 'input_tokens', 'output_tokens', 'inference_latency_ms']
    if not set(columns).issubset(outcomes.columns):
        raise ValueError('Outcomes are missing scored response fields')
    if not registry or len(set(registry)) != len(registry):
        raise ValueError('Candidate registry must contain unique candidates')
    if outcomes.empty or outcomes.duplicated(KEY + ['instance_key']).any():
        raise ValueError('Outcomes must be nonempty and unique per request/candidate')
    values = outcomes[['task_score', 'input_tokens', 'output_tokens', 'inference_latency_ms']].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or ((values[:, 0] < 0) | (values[:, 0] > 1)).any()
            or (values[:, 1] <= 0).any() or (values[:, 2] < 0).any() or (values[:, 3] <= 0).any()):
        raise ValueError('Outcomes require finite scores in [0,1], positive latency and valid token counts')
    if requests.empty or requests.duplicated(KEY).any():
        raise ValueError('Requests must have unique nonempty dataset/split/request keys')
    if set(requests.dataset).difference({'gsm8k', 'mbpp'}):
        raise ValueError('Only GSM8K and MBPP are supported in this replay')
    coverage = outcomes.groupby(KEY).instance_key.agg(set)
    expected = set(registry)
    for row in requests[KEY].itertuples(index=False, name=None):
        if row not in coverage.index or not expected.issubset(coverage.loc[row]):
            raise ValueError(f'Missing real candidate outcomes for request {row}')
    needed = ['instance_key', 'memory_mb', 'mean_latency_ms', 'load_time_ms', 'switch_cost_ms']
    if not set(needed).issubset(profiles.columns) or profiles.instance_key.duplicated().any():
        raise ValueError('Profiles require unique canonical candidates and measured load/switch fields')
    selected = profiles.set_index('instance_key').reindex(registry)
    if 'hardware' in selected and selected.hardware.nunique() != 1:
        raise ValueError('Single-device replay requires profiles from one hardware target')
    measurements = selected[needed[1:]].to_numpy(dtype=float)
    if (not np.isfinite(measurements).all() or (measurements[:, :2] <= 0).any()
            or (measurements[:, 2:] < 0).any()):
        raise ValueError('Candidate profiles must have finite positive latency/memory and nonnegative overheads')
    probabilities = requests[[f'prob_{k}' for k in range(5)]].to_numpy(dtype=float)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(1), 1., atol=1e-5)):
        raise ValueError('Frozen difficulty probabilities must be finite and normalized')


def partition_trace(trace, fraction):
    if not 0 < fraction < 1 or len(trace) < 4:
        raise ValueError('Trace split needs a fraction in (0,1) and enough rows')
    times = trace['timestamp'].to_numpy(dtype=float)
    if not np.isfinite(times).all():
        raise ValueError('Trace timestamps must be finite')
    order = np.argsort(times, kind='stable')
    boundary = times[order[int(len(order) * fraction)]]
    first, second = order[times[order] < boundary], order[times[order] >= boundary]
    if len(first) < 2 or len(second) < 2:
        raise ValueError('Trace must have distinct timestamps in both temporal partitions')
    return first, second


def calibrate_arrivals(raw, *, service_s, offered_load):
    """Normalize a trace window's mean interval, retaining its relative bursts.

    This constructs a controlled workload, not the trace's original arrival rate.
    The service estimate must come exclusively from training outcomes/profiles.
    """
    raw = np.asarray(raw, dtype=float)
    if (raw.ndim != 1 or len(raw) < 2 or not np.isfinite(raw).all()
            or (np.diff(raw) < 0).any() or not np.isfinite([service_s, offered_load]).all()
            or service_s <= 0 or offered_load <= 0):
        raise ValueError('Calibration requires chronological finite arrivals and positive service/load')
    span = float(raw[-1] - raw[0])
    if span <= 0:
        raise ValueError('Calibration requires a positive span; all-simultaneous windows are not scalable')
    return (raw - raw[0]) * (len(raw) - 1) * service_s / (offered_load * span)


def build_episode(requests, outcomes, profiles, arrivals, actions, *, registry,
                  deadline_s, memory_budget_mb):
    """One FIFO server: candidates share capacity; unfinished true durations stay hidden."""
    if (len(arrivals) != len(requests) + 1 or len(actions) != len(requests)
            or len(requests) < 1 or not np.isfinite(arrivals).all() or (np.diff(arrivals) < 0).any()):
        raise ValueError('Episode requires chronological arrivals and one extra observation time')
    if not np.isfinite([deadline_s, memory_budget_mb]).all() or deadline_s <= 0 or memory_budget_mb <= 0:
        raise ValueError('Deadline and memory budget must be positive')
    lookup = outcomes.set_index(KEY + ['instance_key'])
    profile = profiles.set_index('instance_key')
    jobs, rows, states, expected = [], [], [], []

    def observable(now, request, index):
        unfinished = [job for job in jobs if job['finish'] > now]
        running = next((job for job in unfinished if job['start'] <= now), None)
        completed = [job for job in jobs if job['finish'] <= now]
        # Estimated service lengths come from profiles, never unfinished actual outcomes.
        work = sum(job['estimated_service'] for job in unfinished if job is not running)
        if running is not None:
            work += max(running['estimated_service'] - (now - running['start']), 0.)
        active = running if running is not None else (completed[-1] if completed else None)
        memory = 0. if active is None else float(profile.loc[active['key'], 'memory_mb']) / memory_budget_mb
        recent = int(((arrivals[:index + 1] >= now - 10.) & (arrivals[:index + 1] <= now)).sum()) / 10.
        previous = -1. if not jobs else jobs[-1]['action'] / max(len(registry) - 1, 1)
        return [float(len(unfinished)), work, float(running is not None), memory,
                0. if index == 0 else float(now - arrivals[index - 1]), recent,
                float(request['dataset'] == 'mbpp'), min(float(request['input_tokens']) / 2048., 1.),
                min(float(request['predicted_output_tokens']) / 512., 1.), deadline_s,
                0. if not completed else completed[-1]['total_latency'], previous,
                *[float(request[f'prob_{k}']) for k in range(5)]]

    for t, request in enumerate(requests.to_dict('records')):
        now = float(arrivals[t])
        state = observable(now, request, t)
        states.append(state)
        index = int(actions[t])
        if not 0 <= index < len(registry):
            raise ValueError('Episode action is outside the candidate registry')
        key = registry[index]
        result = lookup.loc[(*[request[k] for k in KEY], key)]
        prior = jobs[-1]['key'] if jobs else None
        switch = float(profile.loc[key, 'load_time_ms' if prior is None else 'switch_cost_ms']) / 1000.
        if prior == key:
            switch = 0.
        start = max(now, jobs[-1]['finish'] if jobs else now)
        inference = float(result['inference_latency_ms']) / 1000.
        finish = start + switch + inference
        elapsed = finish - now
        estimated = float(profile.loc[key, 'mean_latency_ms']) / 1000. + switch
        quality = float(float(result['task_score']) >= 1. - 1e-9)
        violation = float(not (quality == 1 and elapsed <= deadline_s
                              and float(profile.loc[key, 'memory_mb']) <= memory_budget_mb))
        expected.append(state[1] + estimated)
        jobs.append(dict(key=key, action=index, start=start, finish=finish,
                         estimated_service=estimated, total_latency=elapsed))
        rows.append(dict(**{k: request[k] for k in KEY}, instance_key=key,
                         arrival_s=now, queue_latency_s=start - now, switch_latency_s=switch,
                         measured_inference_latency_s=inference, total_latency_s=elapsed,
                         task_score=float(result['task_score']), strict_quality=quality,
                         constraint_violation=violation, profile_memory_mb=float(profile.loc[key, 'memory_mb'])))
    last = observable(float(arrivals[-1]), requests.iloc[-1].to_dict(), len(requests))
    observation = np.asarray(states[1:] + [last], dtype=np.float32)
    return dict(state=torch.tensor(states, dtype=torch.float32),
                observation=torch.from_numpy(observation),
                action=torch.nn.functional.one_hot(torch.tensor(actions, dtype=torch.long), len(registry)).float(),
                queue_state=torch.from_numpy(np.log1p(observation[:, :1])),
                resource_state=torch.from_numpy(np.column_stack([observation[:, 2:4], np.log1p(observation[:, 1])]).astype(np.float32)),
                quality=torch.tensor([[row['strict_quality']] for row in rows]),
                latency=torch.tensor([[np.log1p(row['total_latency_s'])] for row in rows], dtype=torch.float32),
                constraint_violation=torch.tensor([[row['constraint_violation']] for row in rows]),
                baseline_latency=torch.tensor(expected, dtype=torch.float32).reshape(-1, 1), rows=rows)


def frozen_request_features(*, labels_path, probes_path, cache_dir, stage1_checkpoint,
                            source_outcomes, data_root):
    """Read audited Stage-1 probabilities from the existing Stage-2 feature cache."""
    labels = pd.read_parquet(labels_path)
    probes = pd.read_parquet(probes_path)
    first = torch.load(stage1_checkpoint, map_location='cpu', weights_only=True)
    leading_hashes = [sha256(labels_path), sha256(probes_path), sha256(stage1_checkpoint)]
    required_hashes = {*leading_hashes, *[sha256(path) for path in source_outcomes]}
    for dataset, split in labels[['dataset', 'split']].drop_duplicates().itertuples(index=False):
        required_hashes.add(sha256(Path(data_root) / dataset / f'{split}.jsonl'))
    candidates = []
    for path in sorted(Path(cache_dir).glob('*.pt')):
        cache = torch.load(path, map_location='cpu', weights_only=True)
        signature = cache.get('signature', {})
        inputs = signature.get('inputs', [])
        if (signature.get('schema') == 'probe_features_v1'
                and signature.get('feature_schema') == list(FEATURE_SCHEMA)
                and inputs[:3] == leading_hashes
                and required_hashes.issubset(inputs)
                and signature.get('output_token_priors') == first['output_token_priors']
                and signature.get('length_max') == first['length_normalization_max']):
            candidates.append((path, cache))
    if len(candidates) != 1:
        raise ValueError('Need exactly one matching frozen difficulty feature cache; reuse the Stage-2 --feature-cache-dir and source files')
    path, cache = candidates[0]
    _, truth, probabilities, _, protocol = cache['values']
    expected = labels.label.map({name: k for k, name in enumerate(['level_0', 'level_1', 'level_2', 'level_3', 'bot'])}).to_numpy()
    if not np.array_equal(truth.numpy(), expected) or probabilities.shape != (len(labels), 5):
        raise ValueError('Difficulty cache row order or dimensions do not match labels')
    if probes.duplicated(KEY).any() or labels.duplicated(KEY).any():
        raise ValueError('Difficulty artifacts contain duplicate request keys')
    if set(probes.protocol_hash.astype(str)) != {protocol}:
        raise ValueError('Difficulty probe protocol changed')
    frame = labels[KEY].copy()
    for k in range(5):
        frame[f'prob_{k}'] = probabilities[:, k].numpy()
    frame['predicted_output_tokens'] = frame.dataset.map(first['output_token_priors'])
    if frame.predicted_output_tokens.isna().any() or (frame.predicted_output_tokens <= 0).any():
        raise ValueError('Frozen checkpoint is missing positive output length priors')
    return frame, path


def create_replay_dataset(*, train_outcomes, val_outcomes, profiles, trace, train_requests,
                          val_requests, config):
    registry = sorted(profiles.instance_key.astype(str))
    validate_tables(train_outcomes, profiles, train_requests, registry)
    validate_tables(val_outcomes, profiles, val_requests, registry)
    if set(train_outcomes.split) != {'train'} or set(val_outcomes.split) != {'validation'}:
        raise ValueError('Replay outcomes require distinct train and validation splits')
    if set(zip(train_requests.dataset, train_requests.request_id)).intersection(zip(val_requests.dataset, val_requests.request_id)):
        raise ValueError('Replay train/validation request leakage')
    partitions = partition_trace(trace, float(config['trace_train_fraction']))
    train_deltas = np.diff(trace.iloc[partitions[0]].timestamp.to_numpy(dtype=float))
    mean_delta = float(train_deltas.mean())
    if mean_delta <= 0:
        raise ValueError('Training trace has no positive elapsed duration')
    service = float(train_outcomes.inference_latency_ms.mean()) / 1000.
    service += float(profiles.switch_cost_ms.mean()) / 1000. * (1. - 1. / len(registry))
    batches, audit = {}, []
    length = int(config['sequence_length'])
    if length < 2:
        raise ValueError('Sequence length must be at least two')
    levels = np.asarray(config['offered_load_levels'], dtype=float)
    if not len(levels) or not np.isfinite(levels).all() or (levels <= 0).any():
        raise ValueError('Offered load levels must be finite and positive')
    method = config.get('arrival_calibration', 'global_mean_v1')
    if method not in ('global_mean_v1', 'window_mean_v2'):
        raise ValueError('Unknown arrival calibration method')
    excluded_windows = {}
    for phase, outcomes, requests, indices in [('train', train_outcomes, train_requests, partitions[0]),
                                              ('validation', val_outcomes, val_requests, partitions[1])]:
        rng = np.random.default_rng(int(config['seed']) + (0 if phase == 'train' else 1))
        blocks = np.arange(0, len(indices) - length, length + 1)
        excluded_windows[phase] = 0
        if method == 'window_mean_v2':
            timestamps = trace.iloc[indices].timestamp.to_numpy(dtype=float)
            valid = timestamps[blocks + length] > timestamps[blocks]
            excluded_windows[phase] = int((~valid).sum())
            blocks = blocks[valid]
        count = int(config['train_episodes' if phase == 'train' else 'validation_episodes'])
        if not 0 < count <= len(blocks):
            raise ValueError(f'{phase} requires enough non-overlapping trace blocks for {count} episodes')
        episodes = []
        for episode_id, start in enumerate(rng.choice(blocks, count, replace=False)):
            positions = indices[start:start + length + 1]
            raw = trace.iloc[positions].timestamp.to_numpy(dtype=float)
            load = float(levels[episode_id % len(levels)])
            arrivals = (calibrate_arrivals(raw, service_s=service, offered_load=load)
                        if method == 'window_mean_v2'
                        else (raw - raw[0]) * service / (load * mean_delta))
            selected = requests.iloc[rng.integers(len(requests), size=length)].reset_index(drop=True)
            actions = rng.integers(len(registry), size=length)
            episode = build_episode(selected, outcomes, profiles, arrivals, actions, registry=registry,
                                    deadline_s=float(config['deadline_s']), memory_budget_mb=float(config['memory_budget_mb']))
            rows = episode.pop('rows')
            span = float(arrivals[-1] - arrivals[0])
            realized = sum(row['switch_latency_s'] + row['measured_inference_latency_s'] for row in rows) / span if span > 0 else None
            nominal = service * length / span if span > 0 else None
            audit.extend(dict(**row, replay_split=phase, episode=episode_id, step=t,
                              trace_row=int(positions[t]), offered_load=load,
                              nominal_load_check=nominal, realized_load=realized,
                              raw_window_span_s=float(raw[-1] - raw[0]), window_span_s=span,
                              arrival_calibration=method) for t, row in enumerate(rows))
            episodes.append(episode)
        batches[phase] = {key: torch.stack([episode[key] for episode in episodes]) for key in episodes[0]}
    baseline = {}
    for task, group in train_outcomes.groupby('dataset'):
        baseline[str(task)] = {key: float((part.task_score >= 1. - 1e-9).mean())
                               for key, part in group.groupby('instance_key')}
    return dict(schema=SCHEMA, batches=batches, registry=registry, state_names=STATE_NAMES,
                resource_names=RESOURCE_NAMES, quality_baseline=baseline, config=dict(config),
                trace_partition_boundary=float(trace.iloc[partitions[1][0]].timestamp),
                workload_calibration=dict(method=method, mean_train_trace_interval=mean_delta,
                    expected_train_service_s=service, excluded_zero_span_windows=excluded_windows,
                    service_source='training_scored_outcomes_and_profile_switch_proxy')), pd.DataFrame(audit)
