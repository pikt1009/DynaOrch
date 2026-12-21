"""Prepare multi-node RSSM sequences on CPU from immutable scored replay."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from .session import SCHEMA, MultiNodeSession, resolve_nodes, contract, digest, validate_config
from ..routing.residency_audit import branch_quality_fits, score_targets
from ..routing.service_time import fit_service_times, service_contract
from ..routing.prepare import ROUTING_SCHEMA
from ..world_model.replay import sha256


def _prevalence(source, actions):
    unique = {}
    for ep in source['episodes']['train']:
        for t, key in enumerate(zip(ep['datasets'], ep['request_ids'])):
            unique[key] = (ep['quality'][t] >= 1 - 1e-9).float()
    result = {}
    for task in sorted({key[0] for key in unique}):
        mean = torch.stack([value for key, value in unique.items() if key[0] == task]).mean(0)
        result[task] = [0. if action['kind'] == 'reject' else float(mean[action['registry_index']]) for action in actions]
    return result


def build_dataset(source, config):
    validate_config(config)
    if not source['episodes']['train'] or not source['episodes']['validation']:
        raise ValueError('Both training and validation episodes are required')
    keys = {phase: {(task, rid) for ep in source['episodes'][phase]
                    for task, rid in zip(ep['datasets'], ep['request_ids'])}
            for phase in ('train', 'validation')}
    if keys['train'] & keys['validation']:
        raise ValueError('Training and validation request identities overlap')
    catalog = dict(source['catalog'])
    catalog['service_model'] = fit_service_times(source, ridge=config['service_ridge'])
    catalog['queue_work_contract'] = service_contract(catalog)
    nodes = resolve_nodes(catalog, config)
    spec = contract(nodes, catalog, config)
    fits = branch_quality_fits(source, config['quality_ridge'])
    batches, audit = {}, []
    lengths = {len(ep['context']) for phase in ('train', 'validation') for ep in source['episodes'][phase]}
    if len(lengths) != 1:
        raise ValueError('Use equal-length source sequences; no padding or silently dropped requests')
    targets = ('state', 'observation', 'action', 'queue_state', 'resource_state',
               'quality', 'latency', 'constraint_violation', 'baseline_latency_s')
    for phase in ('train', 'validation'):
        sequences = {key: [] for key in targets}
        for mode_id, mode in enumerate(config['teacher_modes']):
            for ep_id, ep in enumerate(source['episodes'][phase]):
                session = MultiNodeSession(ep, catalog, nodes, config)
                generator = torch.Generator().manual_seed(int(config['seed']) + mode_id*100000 + ep_id)
                rows = {key: [] for key in targets}
                while not session.env.done:
                    session.begin_decision()
                    state, mask = session.state(), session.mask()
                    legal = mask.nonzero().flatten()
                    if mode == 'explore':
                        action = int(legal[torch.randint(len(legal), (1,), generator=generator).item()])
                    elif mode == 'round_robin':
                        action = int(legal[(ep_id + session.env.cursor) % len(legal)])
                    elif bool(mask[-1]):
                        action = len(session.actions) - 1
                    else:
                        scores, _, _ = score_targets(session.env, fits, config)
                        action = max((i for i in legal.tolist()), key=lambda i: (
                            scores[(session.actions[i]['node_index'], session.actions[i]['registry_index'])], -i))
                    chosen = session.actions[action]
                    if chosen['kind'] == 'reject':
                        baseline = float(state[len(nodes)*17])
                    else:
                        baseline = session.env.estimates()[(chosen['node_index'], chosen['registry_index'])]
                    t = session.env.cursor
                    allowed = session.env.episode['allowed_nodes'][t]
                    probed = t in session.env.probed
                    probe_node = session.env._probe_node()
                    unsafe_probe = probed and nodes[probe_node]['id'] not in allowed
                    record = session.step(action)
                    feedback = session.feedback()
                    queue = sum(float(feedback[n*17]) for n in range(len(nodes)))
                    busy = sum(float(feedback[n*17 + 2]) for n in range(len(nodes))) / len(nodes)
                    memory = sum(float(feedback[n*17 + 3]) * nodes[n]['memory_budget_mb'] for n in range(len(nodes)))
                    memory /= sum(node['memory_budget_mb'] for node in nodes)
                    work = sum(float(feedback[n*17 + 1]) for n in range(len(nodes)))
                    values = dict(state=state, observation=feedback,
                        action=torch.nn.functional.one_hot(torch.tensor(action), len(session.actions)).float(),
                        queue_state=torch.tensor([math.log1p(queue)]),
                        resource_state=torch.tensor([busy, memory, math.log1p(work)]),
                        quality=torch.tensor([record['quality']]),
                        latency=torch.tensor([math.log1p(record['latency_s'])]),
                        constraint_violation=torch.tensor([1. - record['joint_satisfied']]),
                        baseline_latency_s=torch.tensor([baseline]))
                    for key in targets:
                        rows[key].append(values[key])
                    record.update(phase=phase, teacher_mode=mode, episode=ep_id,
                                  unauthorized_probe=int(unsafe_probe))
                    audit.append(record)
                session.env.drain()
                for key in targets:
                    sequences[key].append(torch.stack(rows[key]))
        batches[phase] = {key: torch.stack(value) for key, value in sequences.items()}
    violations = sum(row['safety_violation'] + row['unauthorized_probe'] for row in audit)
    if violations:
        raise RuntimeError('Authorization violation in teacher preparation')
    report = dict(violations=violations, events=len(audit),
        private_events=sum(row['private_request'] for row in audit),
        refusals=sum(row['rejected'] for row in audit),
        successful_probes=sum(row['used_probe'] for row in audit),
        policy_metadata_source='synthetic_request_hash_unless_caller_authorization_present',
        scope='authorization compliance in simulated topology, not content safety or TEE security')
    result = dict(schema=SCHEMA, contract=spec, contract_hash=digest(spec),
        batches=batches, catalog=catalog, nodes=nodes, actions=spec['actions'], state_names=spec['state_names'],
        resource_names=['mean_node_busy', 'aggregate_resident_memory_fraction', 'log1p_total_queue_work_s'],
        episodes=source['episodes'], quality_baseline=_prevalence(source, spec['actions']),
        safety_audit=report, queue_work_contract=service_contract(catalog), config=copy.deepcopy(config),
        provenance=dict(source.get('provenance', {}), topology='capacity_matched_logical_nodes_not_physical_edge',
            queue='independent_node_fifo_replay', switching='fixed_residency_forwarding_and_profile_coldstart_proxy',
            resource='training_task_length_node_work_and_summed_resident_profile_memory',
            privacy='synthetic_policy_tags_not_dataset_sensitivity_labels',
            decision_cost='fixed_declared_simulation_cost_not_measured_controller_latency',
            world_model_scope='H1_joint_multinode_forecasting_not_yet_GRPO_routing'))
    return result, audit


def run(args):
    started = time.perf_counter()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    torch.set_num_threads(int(cfg['cpu_threads']))
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory; source datasets are never overwritten')
    original_hash = sha256(args.source)
    if cfg.get('source_replay_sha256') and cfg['source_replay_sha256'] != original_hash:
        raise ValueError('Source replay hash does not match the declared experiment')
    source = torch.load(args.source, map_location='cpu', weights_only=True)
    if source.get('schema') != ROUTING_SCHEMA:
        raise ValueError('Expected the scored single-device routing source, not a world-model checkpoint')
    payload, audit = build_dataset(source, cfg)
    payload['source_replay_sha256'] = original_hash
    if sha256(args.source) != original_hash:
        raise RuntimeError('Source replay changed during preparation')
    output.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output/'replay.pt')
    pd.DataFrame(audit).to_parquet(output/'teacher_decisions.parquet', index=False)
    report = dict(schema=SCHEMA, source_replay_sha256=original_hash, dataset_sha256=sha256(output/'replay.pt'),
        state_dim=len(payload['state_names']), action_dim=len(payload['actions']), contract_hash=payload['contract_hash'],
        shapes={phase: {key: list(value.shape) for key, value in batch.items()} for phase, batch in payload['batches'].items()},
        safety_audit=payload['safety_audit'], elapsed_s=time.perf_counter()-started, provenance=payload['provenance'])
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p))
        for p in (args.source, args.config)], outputs=[dict(path=p.name, sha256=sha256(p))
        for p in (output/'replay.pt', output/'teacher_decisions.parquet', output/'summary.json')]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='service_trajectory_seed2026/routing.pt')
    parser.add_argument('--config', default='configs/multinode_stage1.yaml')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
