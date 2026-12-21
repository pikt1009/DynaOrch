"""Refresh queue observations and run the small-model stage from existing scored replay."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import yaml

from ..world_model import train as wm_train
from ..world_model.replay import sha256, SCHEMA, STATE_NAMES
from . import train as routing_train
from .prepare import ROUTING_SCHEMA
from .replay import RoutingEnvironment
from .service_time import fit_service_times, service_contract


def rebuild_teacher_batches(source, anchor):
    """Change observables, not requests, arrivals, teacher actions or execution."""
    catalog = dict(source['catalog'], service_model=fit_service_times(source))
    catalog['queue_work_contract'] = service_contract(catalog)
    refreshed = dict(source, catalog=catalog)
    batches, diagnostics = {}, {}
    for phase in ('train', 'validation'):
        old = anchor['batches'][phase]
        episodes = source['episodes'][phase]
        if len(episodes) != len(old['state']):
            raise ValueError('Teacher and routing episode counts differ')
        rebuilt, old_errors, new_errors = [], [], []
        for i, ep in enumerate(episodes):
            if (ep['context'].shape != old['state'][i].shape
                    or not torch.allclose(ep['context'][:, 6:10], old['state'][i, :, 6:10], atol=1e-6)
                    or not torch.allclose(ep['context'][:, 12:], old['state'][i, :, 12:], atol=1e-6)):
                raise ValueError('Teacher and routing request contexts differ')
            env = RoutingEnvironment(ep, catalog)
            states, observations, records = [], [], []
            for action in old['action'][i].argmax(-1).tolist():
                states.append(env.state())
                records.append(env.step(action, teacher_only_allow_memory_violation=True))
                observations.append(env.observation())
            # Read the last observation before drain; do not jump to all-completed feedback.
            env.drain()
            state, observation = torch.stack(states), torch.stack(observations)
            latency = torch.tensor([[row['latency_s']] for row in records]).log1p()
            quality = torch.tensor([[row['quality']] for row in records])
            violation = (old['constraint_violation'][i].clone() if 'constraint_violation' in old else
                         torch.tensor([[1. - row['joint_satisfied']] for row in records]))
            if (not torch.allclose(latency, old['latency'][i], atol=2e-5, rtol=2e-5)
                    or not torch.equal(quality, old['quality'][i])):
                raise ValueError('Refreshing queue work changed original execution labels')
            rebuilt.append(dict(state=state, observation=observation, action=old['action'][i].clone(),
                queue_state=observation[:, :1].log1p(),
                resource_state=torch.cat((observation[:, 2:4], observation[:, 1:2].log1p()), -1),
                quality=quality, latency=latency,
                constraint_violation=violation,
                baseline_latency=torch.tensor([[float(state[t, 1]) + row['estimated_s']] for t, row in enumerate(records)])))
            waiting = torch.tensor([row['queue_s'] for row in records])
            old_errors.append((old['state'][i, :, 1] - waiting).abs())
            new_errors.append((state[:, 1] - waiting).abs())
        batches[phase] = {key: torch.stack([row[key] for row in rebuilt]) for key in rebuilt[0]}
        diagnostics[phase] = dict(old_queue_work_mae_s=float(torch.cat(old_errors).mean()),
                                 refreshed_queue_work_mae_s=float(torch.cat(new_errors).mean()))
    updated = dict(anchor, schema=SCHEMA, batches=batches,
        queue_work_contract=catalog['queue_work_contract'], service_model=catalog['service_model'],
        config=dict(anchor['config'], queue_work_contract=catalog['queue_work_contract']),
        provenance=dict(anchor['provenance'], resource='training_task_length_queue_work_and_profile_memory'))
    refreshed['provenance'] = dict(source['provenance'], resource=updated['provenance']['resource'])
    refreshed['queue_refresh_diagnostics'] = diagnostics
    return updated, refreshed


def bind_refreshed_world_model(refreshed, anchor_path, checkpoint_path):
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if (saved.get('training_protocol') != 'recurrent_prior_supervision_v1'
            or saved.get('metadata', {}).get('dataset_sha256') != sha256(anchor_path)
            or saved['metadata'].get('queue_work_contract') != service_contract(refreshed['catalog'])
            or saved['metadata'].get('state_names') != STATE_NAMES
            or saved['model_config']['action_dim'] != len(refreshed['catalog']['registry'])):
        raise ValueError('Refreshed world model does not match queue-work data/contract')
    bound = dict(refreshed, world_model_checkpoint=str(checkpoint_path), linear_baseline_anchor=str(anchor_path))
    bound['metadata'] = dict(refreshed['metadata'], world_model_dataset_sha256=sha256(anchor_path),
        world_model_checkpoint_sha256=sha256(checkpoint_path), queue_work_contract=service_contract(refreshed['catalog']))
    return bound


def run(args):
    started = time.perf_counter()
    source_path, config_path, output = Path(args.source_routing), Path(args.config), Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new stage directory; old experiments are never overwritten')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    torch.set_num_threads(int(config['cpu_threads']))
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    if source.get('schema') != ROUTING_SCHEMA:
        raise ValueError('Unsupported source routing replay')
    anchor_path, old_checkpoint = Path(source['linear_baseline_anchor']), Path(source['world_model_checkpoint'])
    if (sha256(anchor_path) != source['metadata']['world_model_dataset_sha256']
            or sha256(old_checkpoint) != source['metadata']['world_model_checkpoint_sha256']):
        raise ValueError('Source world-model artifacts changed')
    anchor = torch.load(anchor_path, map_location='cpu', weights_only=True)
    if anchor['registry'] != source['catalog']['registry'] or anchor['state_names'] != STATE_NAMES:
        raise ValueError('Source world-model candidate/state order differs')
    updated, refreshed = rebuild_teacher_batches(source, anchor)
    output.mkdir(parents=True, exist_ok=True)
    new_anchor = output/'world_model_replay.pt'
    torch.save(updated, new_anchor)
    wm_config = dict(anchor['config'], **config['world_model_training'])
    wm_config['seed'] = config['seed']
    wm_config_path = output/'world_model_config.yaml'
    wm_config_path.write_text(yaml.safe_dump(wm_config), encoding='utf-8')
    print('Step 1/4: preserved requests/arrivals/outcomes; rebuilt queue state:', refreshed['queue_refresh_diagnostics'], flush=True)
    wm_report = wm_train.run(wm_train.build_parser().parse_args([
        '--config', str(wm_config_path), '--dataset', str(new_anchor), '--device', args.device,
        '--out-dir', str(output/'world_model')]))
    print('Step 2/4: small RSSM retrained on matching queue observations', flush=True)
    bound = bind_refreshed_world_model(refreshed, new_anchor, output/'world_model/best.pt')
    routing_path = output/'routing.pt'
    torch.save(bound, routing_path)
    routing_config = {key: value for key, value in config.items() if key != 'world_model_training'}
    routing_config.update(world_model_dataset=str(new_anchor), world_model_checkpoint=str(output/'world_model/best.pt'))
    routing_config_path = output/'routing_config.yaml'
    routing_config_path.write_text(yaml.safe_dump(routing_config), encoding='utf-8')
    print('Step 3/4: GRPO complete-trajectory group feedback; no new LLM generation', flush=True)
    policy_report = routing_train.run(routing_train.build_parser().parse_args([
        '--config', str(routing_config_path), '--dataset', str(routing_path), '--device', args.device,
        '--methods', *args.methods, '--out-dir', str(output/'policies')]))
    checks = {}
    for method in args.methods:
        frozen = routing_train.run(routing_train.build_parser().parse_args([
            '--config', str(routing_config_path), '--dataset', str(routing_path), '--device', args.device,
            '--evaluate-only', '--checkpoint', str(output/f'policies/{method}/best.pt'),
            '--out-dir', str(output/f'frozen_{method}')]))
        before = dict(policy_report['results'][method]['validation'])
        after = dict(frozen['results'][method]['validation'])
        before.pop('mean_decision_compute_ms')
        after.pop('mean_decision_compute_ms')
        if before != after:
            raise ValueError(f'Frozen metrics did not reproduce for {method}')
        checks[method] = True
    report = dict(mode='service_trajectory_stage', source_routing_sha256=sha256(source_path),
        routing_sha256=sha256(routing_path), queue_work_contract=service_contract(bound['catalog']),
        queue_estimation=refreshed['queue_refresh_diagnostics'], world_model=wm_report,
        routing=policy_report, frozen_checks=checks, elapsed_s=time.perf_counter()-started,
        unchanged=['requests', 'arrivals', 'measured_answers', 'measured_service_times', 'budgets', 'switching_proxies'],
        excluded=['new_llm_generation', 'new_docker_scoring', 'slow_orchestration', 'physical_edge_cloud', 'independent_test'])
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p)) for p in
        (source_path, config_path, anchor_path, old_checkpoint)], outputs=[dict(path=str(p.relative_to(output)), sha256=sha256(p))
        for p in output.rglob('*') if p.is_file()]), indent=2), encoding='utf-8')
    print(f'Step 4/4: frozen checks passed; elapsed_s={report["elapsed_s"]:.1f}', flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-routing', default='artifacts/routing/replay_v1/routing.pt')
    parser.add_argument('--config', default='configs/routing_service_trajectory.yaml')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--methods', nargs='+', choices=['world_model', 'linear', 'none'], default=['world_model', 'linear', 'none'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    return parser


if __name__ == '__main__':
    report = run(build_parser().parse_args())
    print(json.dumps(dict(elapsed_s=report['elapsed_s'], frozen_checks=report['frozen_checks']), indent=2))
