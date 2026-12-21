"""Prepare auditable scored-response replay sequences without generating answers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from .replay import (KEY, create_replay_dataset, frozen_request_features, sha256,
                     validate_tables)
from .diagnostics import workload_summary


def run(args):
    path = Path(args.config)
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    phases = {}
    sources = [path, Path(config['profiles']), Path(config['trace']),
               Path(config['stage1_checkpoint']), Path(config['stage2_checkpoint'])]
    first = torch.load(config['stage1_checkpoint'], map_location='cpu', weights_only=True)
    second = torch.load(config['stage2_checkpoint'], map_location='cpu', weights_only=True)
    if second.get('stage1_sha256') != sha256(config['stage1_checkpoint']):
        raise ValueError('Frozen difficulty checkpoints are not aligned')
    profiles = pd.read_parquet(config['profiles'])
    trace = pd.read_parquet(config['trace'])
    for phase in ['train', 'validation']:
        spec = config[phase]
        paths = [Path(value) for value in spec['outcomes']]
        outcomes = pd.concat([pd.read_parquet(value) for value in paths], ignore_index=True)
        if set(outcomes['split']) != {phase}:
            raise ValueError(f'{phase} outcomes contain wrong data splits')
        request_features, cached = frozen_request_features(
            labels_path=spec['difficulty_labels'], probes_path=spec['difficulty_probes'],
            cache_dir=config['difficulty_cache_dir'], stage1_checkpoint=config['stage1_checkpoint'],
            source_outcomes=paths, data_root=config['data_root'])
        lengths = outcomes.groupby(KEY, as_index=False).input_tokens.median()
        lengths['input_tokens'] = lengths.input_tokens.round().astype(int)
        # Only requests with complete scored outcomes participate; no label-driven selection.
        requests = lengths.merge(request_features, on=KEY, how='left', validate='one_to_one')
        validate_tables(outcomes, profiles, requests, sorted(profiles.instance_key.astype(str)))
        phases[phase] = (outcomes, requests)
        sources.extend([*paths, Path(spec['difficulty_labels']), Path(spec['difficulty_probes']), cached])
        for dataset in requests.dataset.unique():
            sources.append(Path(config['data_root']) / dataset / f'{phase}.jsonl')
    if len(profiles) < 2:
        raise ValueError('World-model actions require at least two profiled candidates')
    report = dict(mode='preflight', hardware='one shared device', candidates=len(profiles),
                  train_requests=len(phases['train'][1]), validation_requests=len(phases['validation'][1]),
                  train_outcomes=len(phases['train'][0]), validation_outcomes=len(phases['validation'][0]),
                  trace_rows=len(trace), difficulty_input='frozen_stage1_probabilities',
                  stage1_sha256=sha256(config['stage1_checkpoint']),
                  stage2_sha256=sha256(config['stage2_checkpoint']))
    if args.validate_only:
        # Exercise temporal splitting and coverage without encoding or training.
        from .replay import partition_trace
        partition_trace(trace, float(config['trace_train_fraction']))
        return report
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    dataset, rows = create_replay_dataset(
        train_outcomes=phases['train'][0], val_outcomes=phases['validation'][0],
        profiles=profiles, trace=trace, train_requests=phases['train'][1],
        val_requests=phases['validation'][1], config=config)
    dataset['provenance'] = dict(quality='scored_real_outcomes_strict_success',
        inference_latency='measured_per_request_per_candidate', queue='single_device_fifo_replay',
        switching='profile_load_time_proxy', resource='profile_memory_and_simulated_busy_status',
        arrival=('temporally_partitioned_window_normalized_burstgpt_shape'
                 if config.get('arrival_calibration') == 'window_mean_v2'
                 else 'temporally_partitioned_and_training_calibrated_burstgpt'),
        difficulty='frozen_stage1_cache', excluded=['temperature', 'energy', 'safety_claims'],
        **{key: report[key] for key in ['stage1_sha256', 'stage2_sha256']})
    output.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output / 'replay.pt')
    rows.to_parquet(output / 'transitions.parquet', index=False)
    report.update(mode='prepared', sequence_length=config['sequence_length'],
                  train_episodes=config['train_episodes'], validation_episodes=config['validation_episodes'],
                  dataset_sha256=sha256(output / 'replay.pt'), provenance=dataset['provenance'],
                  workload_calibration=dataset['workload_calibration'],
                  workload_summary=workload_summary(rows, float(config['deadline_s'])))
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    manifest = dict(inputs=[dict(path=str(value), sha256=sha256(value)) for value in dict.fromkeys(sources)],
                    outputs=[dict(path=str(output / name), sha256=sha256(output / name))
                             for name in ['replay.pt', 'transitions.parquet', 'summary.json', 'resolved_config.yaml']])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/world_model_autodl.yaml')
    parser.add_argument('--out-dir', default='artifacts/world_model/replay_v1')
    parser.add_argument('--validate-only', action='store_true')
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
