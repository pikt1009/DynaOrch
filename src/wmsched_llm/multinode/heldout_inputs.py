"""Held-out workload preparation using only existing frozen fits and measured answers."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch

from ..difficulty.probe_model import FEATURE_SCHEMA, ProbeCategoricalDifficultyClassifier
from ..world_model.replay import KEY, calibrate_arrivals, frozen_request_features, partition_trace, sha256


DATASET = 'artifacts/multinode/stage1_v1/replay.pt'
DATASET_SHA256 = 'd12f7b85b4b12c103ad4a741cdadc26939fc9843a12dd5f81037cf1a7ca56f95'
PREDICTOR = 'artifacts/multinode/request_quality_semantic_frozen_20261022/best.pt'
OUTCOMES = ('artifacts/outcomes/gsm8k_test_reference.parquet',
            'artifacts/outcomes/mbpp_test_reference.parquet')
LABELS = 'artifacts/difficulty/test_labels.parquet'
PROBES = 'artifacts/difficulty/probes/test.parquet'
FIRST = 'runs/difficulty/final_v6/best.pt'
SECOND = 'runs/difficulty/stage2_categorical_v1/best.pt'


def verify_bundle(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != 'frozen_routing_test_handoff_v1' or manifest.get('weights_updated') is not False:
        raise ValueError('Unrecognized frozen artifact handoff')
    root = bundle / 'project'
    records = manifest['files']
    names = [item['path'] for item in records]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate artifact paths')
    for item in records:
        name = PurePosixPath(item['path'])
        path = root / str(name)
        if (name.is_absolute() or '..' in name.parts or ':' in str(name) or '\\' in str(name)
                or not path.resolve().is_relative_to(root.resolve()) or not path.is_file()
                or path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']):
            raise ValueError('Frozen artifact missing, changed or unsafe: ' + str(name))
    if sha256(root / DATASET) != DATASET_SHA256:
        raise ValueError('Unreviewed training replay')
    expected = {(method, seed) for method in ('rssm', 'mlp_capacity', 'rssm_reset',
                'no_credit_spending', 'no_probe', 'no_latency_risk') for seed in (2026, 2027, 2028)}
    policies = manifest['policies']
    if len(policies) != 18 or {(p['method'], p['seed']) for p in policies} != expected:
        raise ValueError('Exactly 18 reviewed policies are required')
    for policy in policies:
        if policy['checkpoint'] not in names or sha256(root / policy['checkpoint']) != policy['checkpoint_sha256']:
            raise ValueError('Policy checkpoint hash mismatch')
    return root, manifest


def unused_trace_windows(timestamps, indices, excluded_rows, length, count, seed):
    timestamps, indices = np.asarray(timestamps, dtype=float), np.asarray(indices, dtype=int)
    if length < 1 or count < 1 or not np.isfinite(timestamps).all():
        raise ValueError('Invalid held-out trace window request')
    candidates = []
    for start in range(0, len(indices) - length, length + 1):
        rows = indices[start:start + length + 1]
        raw = timestamps[rows]
        if (not set(map(int, rows)).intersection(excluded_rows) and raw[-1] > raw[0]
                and (np.diff(raw) >= 0).all()):
            candidates.append(rows.tolist())
    if len(candidates) < count:
        raise ValueError('Not enough unused positive-span trace windows')
    chosen = np.random.default_rng(seed).choice(len(candidates), count, replace=False)
    return [candidates[int(i)] for i in chosen]


def audited_arrival_windows(root, count, seed):
    root = Path(root)
    source_path = root / 'service_trajectory_seed2026/world_model_replay.pt'
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    archive_manifest = json.loads((root / 'service_trajectory_seed2026/manifest.json').read_text())
    hashes = {PurePosixPath(item['path'].replace('\\', '/')).name: item['sha256']
              for item in archive_manifest['outputs']}
    if hashes.get('world_model_replay.pt') != sha256(source_path):
        raise ValueError('Arrival anchor hash changed')
    prior_manifest = json.loads((root / 'artifacts/world_model/replay_v2/manifest.json').read_text())
    def declared(items, suffix):
        found = [item['sha256'] for item in items if item['path'].replace('\\', '/').endswith(suffix)]
        if len(found) != 1:
            raise ValueError('Ambiguous arrival provenance: ' + suffix)
        return found[0]
    trace_path = root / 'data/processed/burstgpt/trace.parquet'
    audit_path = root / 'artifacts/world_model/replay_v2/transitions.parquet'
    if (sha256(trace_path) != declared(prior_manifest['inputs'], 'burstgpt/trace.parquet')
            or sha256(audit_path) != declared(prior_manifest['outputs'], 'transitions.parquet')):
        raise ValueError('Trace or original transition audit changed')
    trace, audit = pd.read_parquet(trace_path), pd.read_parquet(audit_path)
    cfg = source['config']
    length = int(cfg['sequence_length'])
    parts = partition_trace(trace, cfg['trace_train_fraction'])
    timestamps = trace.timestamp.to_numpy(dtype=float)
    excluded = set()
    for phase, indices, increment in (('train', parts[0], 0), ('validation', parts[1], 1)):
        blocks = np.arange(0, len(indices) - length, length + 1)
        blocks = blocks[timestamps[indices[blocks + length]] > timestamps[indices[blocks]]]
        amount = int(cfg['train_episodes' if phase == 'train' else 'validation_episodes'])
        selected = np.random.default_rng(cfg['seed'] + increment).choice(blocks, amount, replace=False)
        for episode_id, start in enumerate(selected):
            rows = indices[start:start + length + 1]
            recorded = audit[(audit.replay_split == phase) & (audit.episode == episode_id)].sort_values('step')
            if (len(recorded) != length or not np.array_equal(recorded.step.to_numpy(), np.arange(length))
                    or not np.array_equal(recorded.trace_row.to_numpy(), rows[:-1])):
                raise ValueError('Cannot reconstruct original arrival window usage')
            excluded.update(map(int, rows))
    windows = unused_trace_windows(timestamps, parts[1], excluded, length, count, seed)
    service = float(source['workload_calibration']['expected_train_service_s'])
    if source['workload_calibration']['method'] != 'window_mean_v2' or not math.isfinite(service) or service <= 0:
        raise ValueError('Missing frozen training-only service calibration')
    report = dict(selection='unused_validation_partition_blocks_after_excluding_original_windows',
        original_rows_excluded=len(excluded), selected_windows=windows, trace_sha256=sha256(trace_path),
        window_reuse_across_loads=True, expected_train_service_s=service,
        source='normalized_BurstGPT_shape_not_original_absolute_arrival_rate')
    return timestamps, windows, service, cfg, report


def test_requests(root, data):
    root = Path(root)
    labels = pd.read_parquet(root / LABELS)
    outcomes = pd.concat([pd.read_parquet(root / p) for p in OUTCOMES], ignore_index=True)
    probes = pd.read_parquet(root / PROBES)
    if (len(labels) != 1819 or labels.groupby('dataset').size().to_dict() != {'gsm8k': 1319, 'mbpp': 500}
            or set(labels.split) != {'test'} or labels.duplicated(KEY).any() or probes.duplicated(KEY).any()):
        raise ValueError('Invalid held-out request identities')
    request_keys = set(map(tuple, labels[KEY].to_numpy()))
    if request_keys != set(map(tuple, probes[KEY].to_numpy())) or request_keys != set(map(tuple, outcomes[KEY].to_numpy())):
        raise ValueError('Test labels, probes and outcomes must cover the same requests')
    used = {(task, request) for phase in ('train', 'validation') for ep in data['episodes'][phase]
            for task, request in zip(ep['datasets'], ep['request_ids'])}
    if used.intersection((task, request) for task, _, request in request_keys):
        raise ValueError('Held-out routing request leakage')
    first = torch.load(root / FIRST, map_location='cpu', weights_only=True)
    second = torch.load(root / SECOND, map_location='cpu', weights_only=True)
    if (sha256(root / FIRST) != data['provenance']['stage1_sha256']
            or sha256(root / SECOND) != data['provenance']['stage2_sha256']
            or second['stage1_sha256'] != sha256(root / FIRST)
            or second['classifier_type'] != 'categorical_probe_v1'
            or second['feature_schema'] != list(FEATURE_SCHEMA)):
        raise ValueError('Frozen difficulty checkpoint binding mismatch')
    requests, cache_path = frozen_request_features(labels_path=root / LABELS, probes_path=root / PROBES,
        cache_dir=root / 'artifacts/difficulty/feature_cache_v6', stage1_checkpoint=root / FIRST,
        source_outcomes=[root / p for p in OUTCOMES], data_root=root / 'data/processed')
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    features = cache['values'][0]
    dimension = int(second['embedding_dim'])
    if (features.shape != (len(requests), 2 * dimension + 11) or not torch.isfinite(features).all()
            or not torch.allclose(features[:, :dimension].norm(dim=1), torch.ones(len(features)), atol=1e-4)
            or cache['signature']['max_probe_tokens'] != 20):
        raise ValueError('Invalid frozen test feature matrix')
    classifier = ProbeCategoricalDifficultyClassifier(dimension, second['hidden_dims'], second['dropout'])
    classifier.load_state_dict(second['model'])
    classifier.eval().requires_grad_(False)
    temperature = float(second['temperature'])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid frozen probe temperature')
    with torch.no_grad():
        probabilities = (classifier(features) / temperature).softmax(-1)
    if set(probes.protocol_hash.astype(str)) != {second['probe_protocol_hash']}:
        raise ValueError('Test probe protocol changed')
    requests = requests.merge(probes[KEY + ['probe_latency_ms']], on=KEY, validate='one_to_one')
    for k in range(5):
        requests[f'stage2_{k}'] = probabilities[:, k].numpy()
    requests['probe_eligible'] = False
    for task in sorted(data['quality_baseline']):
        policy = second['task_policies'][task]
        threshold = float(policy['trigger_threshold'])
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Invalid frozen probe trigger')
        selected = requests.dataset == task
        requests.loc[selected, 'probe_eligible'] = bool(policy['enabled']) & (
            requests.loc[selected, [f'prob_{k}' for k in range(5)]].max(axis=1) <= threshold)
    lengths = outcomes.groupby(KEY, as_index=False).input_tokens.median()
    requests = requests.merge(lengths, on=KEY, validate='one_to_one')
    bank = dict(keys=[tuple(key) for key in labels[KEY].itertuples(index=False, name=None)],
        embeddings=features[:, :dimension].clone(), stage1_sha256=sha256(root / FIRST),
        cache_signature=cache['signature'], cache_sha256=sha256(cache_path))
    return requests, outcomes, bank


def build_test_episodes(data, requests, outcomes, *, windows, timestamps, service_s,
                        length=32, loads=(.6, .9, 1.2), deadline_s=15., seed=2026):
    if (not len(requests) or set(requests.split) != {'test'} or set(outcomes.split) != {'test'}
            or requests.duplicated(KEY).any() or outcomes.duplicated(KEY + ['instance_key']).any()
            or not loads or len(set(loads)) != len(loads) or any(v <= 0 or not math.isfinite(v) for v in loads)
            or not math.isfinite(deadline_s) or deadline_s <= 0 or length < 1):
        raise ValueError('Invalid fixed test workload contract')
    registry = data['catalog']['registry']
    deployed = {a['instance_key'] for a in data['actions'] if a['kind'] == 'dispatch'}
    expected = {(*key, candidate) for key in requests[KEY].itertuples(index=False, name=None)
                for candidate in deployed}
    observed = set(outcomes[KEY + ['instance_key']].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError('Every test request requires exact deployed candidate coverage')
    numeric = outcomes[['inference_latency_ms', 'task_score']].to_numpy(dtype=float)
    if (not np.isfinite(numeric).all() or (numeric[:, 0] <= 0).any()
            or (numeric[:, 1] < 0).any() or (numeric[:, 1] > 1).any()):
        raise ValueError('Invalid measured test outcomes')
    ordered = requests.sort_values(KEY).iloc[np.random.default_rng(seed).permutation(len(requests))].reset_index(drop=True)
    if len(windows) != math.ceil(len(ordered) / length):
        raise ValueError('Trace window count must match all request groups including the tail')
    lookup = outcomes.set_index(KEY + ['instance_key'])
    covered = torch.tensor([candidate in deployed for candidate in registry])
    episodes = []
    for load in loads:
        for group, start in enumerate(range(0, len(ordered), length)):
            selected = ordered.iloc[start:start + length]
            count = len(selected)
            rows = windows[group][:count + 1]
            if len(rows) != count + 1:
                raise ValueError('Incomplete trace window')
            arrivals = calibrate_arrivals(np.asarray(timestamps)[rows], service_s=service_s, offered_load=load)
            context = torch.zeros(count, 17)
            context[:, 6] = torch.tensor(selected.dataset.map({'gsm8k': 0, 'mbpp': 1}).to_numpy(), dtype=torch.float32)
            context[:, 7] = torch.tensor(selected.input_tokens.to_numpy() / 2048, dtype=torch.float32).clamp(max=1.)
            context[:, 8] = torch.tensor(selected.predicted_output_tokens.to_numpy() / 512, dtype=torch.float32).clamp(max=1.)
            context[:, 9] = deadline_s
            context[:, 12:] = torch.tensor(selected[[f'prob_{k}' for k in range(5)]].to_numpy(), dtype=torch.float32)
            inference = torch.full((count, len(registry)), torch.nan)
            quality = torch.full_like(inference, torch.nan)
            for column, candidate in enumerate(registry):
                if candidate not in deployed:
                    continue
                keys = [(*key, candidate) for key in selected[KEY].itertuples(index=False, name=None)]
                measured = lookup.loc[keys]
                inference[:, column] = torch.tensor(measured.inference_latency_ms.to_numpy() / 1000, dtype=torch.float32)
                quality[:, column] = torch.tensor(measured.task_score.to_numpy(), dtype=torch.float32)
            episodes.append(dict(context=context, arrivals=torch.tensor(arrivals, dtype=torch.float64),
                inference_s=inference, quality=quality, outcome_coverage=covered.clone(),
                stage2_probabilities=torch.tensor(selected[[f'stage2_{k}' for k in range(5)]].to_numpy(), dtype=torch.float32),
                probe_latency_s=torch.tensor(selected.probe_latency_ms.to_numpy() / 1000, dtype=torch.float32),
                probe_eligible=torch.tensor(selected.probe_eligible.to_numpy(), dtype=torch.bool),
                request_ids=selected.request_id.tolist(), datasets=selected.dataset.tolist(), offered_load=float(load)))
    return episodes, dict(requests_per_load=len(requests), rows=len(requests) * len(loads),
        loads=list(loads), seed=seed, sequence_length=length, tail_length=len(requests) % length or length,
        deployment_actions=sorted(deployed), unmeasured_slots='NaN_and_forbidden')
