"""Build all-candidate routing replay from verified V2 artifacts and frozen caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..difficulty.probe_model import FEATURE_SCHEMA, ProbeCategoricalDifficultyClassifier
from ..world_model.replay import KEY, SCHEMA, STATE_NAMES, frozen_request_features, sha256, validate_tables

ROUTING_SCHEMA = 'single_device_routing_replay_v1'


def run(args):
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    anchor_path, checkpoint_path = Path(config['world_model_dataset']), Path(config['world_model_checkpoint'])
    anchor = torch.load(anchor_path, map_location='cpu', weights_only=True)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    registry = anchor['registry']
    registry_hash = hashlib.sha256(json.dumps(registry, separators=(',', ':')).encode()).hexdigest()
    if (anchor.get('schema') != SCHEMA or anchor.get('state_names') != STATE_NAMES
            or anchor.get('workload_calibration', {}).get('method') != 'window_mean_v2'
            or checkpoint.get('training_protocol') != 'recurrent_prior_supervision_v1'
            or checkpoint.get('metadata', {}).get('dataset_sha256') != sha256(anchor_path)
            or checkpoint['metadata'].get('candidate_registry_hash') != registry_hash
            or checkpoint['metadata'].get('state_names') != STATE_NAMES):
        raise ValueError('Routing requires a matching frozen V2 world-model checkpoint and registry')
    source_config = anchor['config']
    source_manifest = anchor_path.parent/'manifest.json'
    manifest = json.loads(source_manifest.read_text(encoding='utf-8'))
    expected_anchor = next((item['sha256'] for item in manifest['outputs'] if Path(item['path']).name == 'replay.pt'), None)
    if expected_anchor != sha256(anchor_path):
        raise ValueError('World-model manifest does not bind this replay.pt')
    for item in manifest['inputs']:
        if sha256(item['path']) != item['sha256']:
            raise ValueError(f"World-model source changed: {item['path']}")
    audit_path = anchor_path.parent/'transitions.parquet'
    expected_audit = next((item['sha256'] for item in manifest['outputs'] if Path(item['path']).name == 'transitions.parquet'), None)
    if expected_audit != sha256(audit_path):
        raise ValueError('World-model transition audit changed')
    audit = pd.read_parquet(audit_path)
    profiles = pd.read_parquet(source_config['profiles']).set_index('instance_key').loc[registry].reset_index()
    first_path, second_path = Path(source_config['stage1_checkpoint']), Path(source_config['stage2_checkpoint'])
    second = torch.load(second_path, map_location='cpu', weights_only=True)
    if (second.get('stage1_sha256') != sha256(first_path)
            or second.get('classifier_type') != 'categorical_probe_v1'
            or second.get('feature_normalization') != 'training_standardization_v1'
            or second.get('feature_schema') != list(FEATURE_SCHEMA)
            or second.get('label_names') != ['level_0', 'level_1', 'level_2', 'level_3', 'bot']
            or 'task_policies' not in second):
        raise ValueError('Stage-2 checkpoint must use the aligned categorical task-guard contract')
    for key, path in [('stage1_sha256', first_path), ('stage2_sha256', second_path)]:
        if anchor['provenance'].get(key) != sha256(path):
            raise ValueError('Difficulty checkpoint changed after world-model preparation')
    temperature = float(second['temperature'])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid frozen Stage-2 temperature')
    classifier = ProbeCategoricalDifficultyClassifier(second['embedding_dim'], second['hidden_dims'], second['dropout'])
    classifier.load_state_dict(second['model'])
    classifier.eval().requires_grad_(False)
    episodes, sources, training_outcomes, probe_identity = {}, [config_path, anchor_path, checkpoint_path, source_manifest, audit_path], None, None
    for phase in ('train', 'validation'):
        spec = source_config[phase]
        outcome_paths = [Path(path) for path in spec['outcomes']]
        outcomes = pd.concat([pd.read_parquet(path) for path in outcome_paths], ignore_index=True)
        requests, cache_path = frozen_request_features(labels_path=spec['difficulty_labels'], probes_path=spec['difficulty_probes'],
            cache_dir=source_config['difficulty_cache_dir'], stage1_checkpoint=first_path,
            source_outcomes=outcome_paths, data_root=source_config['data_root'])
        lengths = outcomes.groupby(KEY, as_index=False).input_tokens.median()
        covered = lengths.merge(requests, on=KEY, how='left', validate='one_to_one')
        validate_tables(outcomes, profiles, covered, registry)
        if set(outcomes.split) != {phase}:
            raise ValueError('Routing outcome splits are invalid')
        cache = torch.load(cache_path, map_location='cpu', weights_only=True)
        probes = pd.read_parquet(spec['difficulty_probes'])
        if set(probes.protocol_hash.astype(str)) != {second['probe_protocol_hash']}:
            raise ValueError('Stage-2 probe protocol changed')
        identities = probes[['probe_model_id', 'probe_revision']].drop_duplicates()
        if len(identities) != 1:
            raise ValueError('Probe artifacts require one fixed model/revision')
        identity = tuple(identities.iloc[0].astype(str))
        if probe_identity is not None and identity != probe_identity:
            raise ValueError('Train/validation probe model revisions differ')
        probe_identity = identity
        latency = probes[KEY + ['probe_latency_ms']]
        enriched = requests.merge(latency, on=KEY, how='left', validate='one_to_one')
        if not np.isfinite(enriched.probe_latency_ms).all() or (enriched.probe_latency_ms < 0).any():
            raise ValueError('Incomplete measured probe latency')
        features = cache['values'][0]
        with torch.no_grad():
            probabilities = torch.softmax(classifier(features) / temperature, dim=-1)
        for k in range(5):
            enriched[f'stage2_{k}'] = probabilities[:, k].numpy()
        enriched['probe_eligible'] = False
        for task in ('gsm8k', 'mbpp'):
            policy = second['task_policies'].get(task, {})
            threshold = float(policy.get('trigger_threshold', 0))
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError('Invalid frozen task probe threshold')
            mask = enriched.dataset == task
            enriched.loc[mask, 'probe_eligible'] = bool(policy.get('enabled', False)) & (enriched.loc[mask, [f'prob_{k}' for k in range(5)]].max(1) <= threshold)
        lookup, request_lookup = outcomes.set_index(KEY + ['instance_key']), enriched.set_index(KEY)
        prepared = []
        batch = anchor['batches'][phase]
        frame = audit[audit.replay_split == phase].sort_values(['episode', 'step'])
        for episode_id in range(len(batch['state'])):
            rows = frame[frame.episode == episode_id]
            length = batch['state'].shape[1]
            if len(rows) != length or not np.array_equal(rows.step.to_numpy(), np.arange(length)):
                raise ValueError('Incomplete world-model episode audit')
            keys = list(rows[KEY].itertuples(index=False, name=None))
            requests_for_episode = request_lookup.loc[keys]
            context = torch.zeros_like(batch['state'][episode_id])
            context[:, 6:10] = batch['state'][episode_id, :, 6:10]
            context[:, 12:] = torch.tensor(requests_for_episode[[f'prob_{k}' for k in range(5)]].to_numpy(), dtype=torch.float32)
            grid = pd.MultiIndex.from_tuples([(*key, action) for key in keys for action in registry], names=KEY + ['instance_key'])
            selected = lookup.reindex(grid)
            inference = torch.tensor(selected.inference_latency_ms.to_numpy().reshape(length, len(registry)) / 1000, dtype=torch.float32)
            quality = torch.tensor(selected.task_score.to_numpy().reshape(length, len(registry)), dtype=torch.float32)
            if not torch.isfinite(inference).all() or not torch.isfinite(quality).all():
                raise ValueError('Missing all-candidate outcomes for routing')
            prepared.append(dict(context=context, arrivals=torch.tensor(np.append(rows.arrival_s.to_numpy(), rows.window_span_s.iloc[0]), dtype=torch.float64),
                inference_s=inference, quality=quality,
                stage2_probabilities=torch.tensor(requests_for_episode[[f'stage2_{k}' for k in range(5)]].to_numpy(), dtype=torch.float32),
                probe_latency_s=torch.tensor(requests_for_episode.probe_latency_ms.to_numpy() / 1000, dtype=torch.float32),
                probe_eligible=torch.tensor(requests_for_episode.probe_eligible.to_numpy(), dtype=torch.bool),
                request_ids=rows.request_id.astype(str).tolist(), datasets=rows.dataset.astype(str).tolist(),
                offered_load=float(rows.offered_load.iloc[0])))
        episodes[phase] = prepared
        if phase == 'train':
            training_outcomes = outcomes
        sources.extend([*outcome_paths, Path(spec['difficulty_labels']), Path(spec['difficulty_probes']), cache_path])
    eligible_probe = training_outcomes[(training_outcomes.model_id == probe_identity[0]) &
        (training_outcomes.revision == probe_identity[1]) & (training_outcomes.quantization == 'bf16')].instance_key.unique().tolist()
    if len(eligible_probe) != 1 or eligible_probe[0] not in registry:
        raise ValueError('Probe must match one profiled BF16 model and exact revision')
    budget, fraction = float(config['probe_budget_s']), float(config['max_probe_fraction'])
    if not math.isfinite(budget) or budget <= 0 or not 0 <= fraction <= 1:
        raise ValueError('Invalid probe time budget or quota')
    catalog = dict(registry=registry, memory_mb=torch.tensor(profiles.memory_mb.to_numpy(), dtype=torch.float32),
        mean_service_s=torch.tensor(profiles.mean_latency_ms.to_numpy() / 1000, dtype=torch.float32),
        load_s=torch.tensor(profiles.load_time_ms.to_numpy() / 1000, dtype=torch.float32),
        switch_s=torch.tensor(profiles.switch_cost_ms.to_numpy() / 1000, dtype=torch.float32),
        memory_budget_mb=float(source_config['memory_budget_mb']), probe_index=registry.index(eligible_probe[0]),
        probe_budget_s=budget, max_probe_fraction=fraction)
    report = dict(mode='routing_preflight', candidates=len(registry), train_episodes=len(episodes['train']),
        validation_episodes=len(episodes['validation']), probe_instance=eligible_probe[0],
        world_model_dataset_sha256=sha256(anchor_path), world_model_checkpoint_sha256=sha256(checkpoint_path),
        stage1_sha256=sha256(first_path), stage2_sha256=sha256(second_path),
        scope='offline all-candidate scored replay; one FIFO GPU; H=1 fast routing; not physical edge-cloud deployment')
    if args.validate_only:
        return report
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(schema=ROUTING_SCHEMA, episodes=episodes, catalog=catalog,
        quality_baseline=anchor['quality_baseline'], metadata=report, config=dict(config),
        linear_baseline_anchor=str(anchor_path), world_model_checkpoint=str(checkpoint_path),
        provenance=dict(anchor['provenance'], difficulty='frozen_stage1_cache_and_residency_budget_gated_stage2',
            probe_cost='measured_short_prefix_latency',
            additional_exclusions=['unmeasured_classifier_and_router_runtime', 'slow_orchestration', 'decomposition', 'physical_edge_cloud']))
    torch.save(payload, output/'routing.pt')
    report.update(mode='routing_prepared', dataset_sha256=sha256(output/'routing.pt'))
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(path), sha256=sha256(path)) for path in dict.fromkeys(sources)],
        outputs=[dict(path=str(output/name), sha256=sha256(output/name)) for name in ('routing.pt', 'summary.json')]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/routing_autodl.yaml')
    parser.add_argument('--out-dir', default='artifacts/routing/replay_v1')
    parser.add_argument('--validate-only', action='store_true')
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
