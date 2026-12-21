"""Local CPU residency, probe and queue ablations on immutable scored outcomes."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .resident_nodes import ResidentNodeEnvironment
from .replay import RoutingEnvironment
from .train import fit_shared_quality, shared_quality, _metrics, _reward
from ..world_model.replay import sha256


def reference_pool(catalog):
    result = [i for i, key in enumerate(catalog['registry']) if '_bf16_' in key]
    if len(result) != 4 or catalog['probe_index'] not in result:
        raise ValueError('Audit expects four profiled BF16 reference models including the exact probe model')
    if float(catalog['memory_mb'][result].sum()) > catalog['memory_budget_mb']:
        raise ValueError('Reference residency exceeds aggregate memory; supply a measured feasible placement')
    return sorted(result, key=lambda i: float(catalog['memory_mb'][i]))


def make_nodes(catalog, topology):
    pool = reference_pool(catalog)
    groups = [pool] if topology['service_multiplier'] == 1 else [pool[:-1], pool[-1:]]
    node_count = len(groups)
    if topology['service_multiplier'] != node_count:
        raise ValueError('Audit preserves aggregate idealized compute: each node receives 1/N capacity')
    available = float(catalog['memory_budget_mb'])
    memory = [float(catalog['memory_mb'][indices].sum()) for indices in groups]
    spare = (available - sum(memory)) / node_count
    return [dict(id=f'logical_node_{n}', instances=indices, memory_budget_mb=memory[n] + spare,
                 service_multiplier=float(topology['service_multiplier']),
                 network_rtt_s=float(topology['network_rtt_s']), probe_access=True)
            for n, indices in enumerate(groups)]


def branch_quality_fits(dataset, ridge):
    first = fit_shared_quality(dataset, ridge=ridge)
    stage2 = dict(dataset, episodes={'train': []})
    for episode in dataset['episodes']['train']:
        ep = dict(episode, context=episode['context'].clone())
        ep['context'][:, 12:] = episode['stage2_probabilities']
        stage2['episodes']['train'].append(ep)
    return first, fit_shared_quality(stage2, ridge=ridge)


def score_targets(env, fits, config, *, ignore_queue=False):
    task = env.episode['datasets'][env.cursor]
    stage2 = env.cursor in env.probed
    fits = fits[int(stage2)]
    # Each quality branch is trained on the same feature source used here.
    q = shared_quality(env.node_state(0), task, fits)
    deadline = float(env.episode['context'][env.cursor, 9])
    estimates = env.estimates()
    scores = {}
    for (node, action), latency in estimates.items():
        if ignore_queue:
            latency -= float(env.node_state(node)[1])
        probability = 1. / (1. + math.exp(max(-60., min(60.,
            (latency - deadline) / config['deadline_softness_s']))))
        quality = float(q[action])
        scores[(node, action)] = (config['joint_weight'] * quality * probability
            + config['quality_weight'] * quality
            - config['latency_weight'] * min(latency / deadline, 4.)
            - config['switch_weight'] * env._reload_cost(node, action) / deadline)
    return scores, estimates, q


def replay(dataset, nodes, fits, config, *, phase, probe=True, ignore_queue=False,
           legacy_reload=False, fixed_target=None, fixed_per_node=None, probe_tasks=None):
    records = []
    catalog = dict(dataset['catalog'], probe_budget_s=config['probe_budget_s'])
    total_initial_load = 0.
    for ep_id, episode in enumerate(dataset['episodes'][phase]):
        env = ResidentNodeEnvironment(episode, catalog, nodes,
            probe_queue_budget_s=config['probe_queue_budget_s'], legacy_reload=legacy_reload)
        total_initial_load += env.initial_load_cost_s
        while not env.done:
            started = time.perf_counter()
            task = episode['datasets'][env.cursor]
            use_probe = probe and (probe_tasks is None or task in probe_tasks)
            status = env.probe_status() if use_probe else 'disabled'
            if use_probe:
                env.maybe_probe()
                status = env.probe_results.get(env.cursor, {}).get('status', status)
            scores, estimates, quality = score_targets(env, fits, config, ignore_queue=ignore_queue)
            if fixed_per_node is not None:
                scores = {target: score for target, score in scores.items()
                          if target[1] == fixed_per_node[target[0]]}
            if not scores:
                raise ValueError('No safe resident action')
            target = fixed_target if fixed_target is not None else max(scores, key=lambda key: (scores[key], -key[0], -key[1]))
            row = env.step(target)
            row.update(episode=ep_id, offered_load=episode['offered_load'],
                       probe_status=status, predicted_quality=float(quality[target[1]]),
                       predicted_latency_s=estimates[target], forecast_changed_action=False,
                       decision_compute_ms=(time.perf_counter() - started) * 1000.)
            records.append(row)
        env.drain()
    metrics = _metrics(records)
    metrics.update(request_target_changes=sum(row['forwarded'] for row in records),
                   cumulative_probe_wait_s=sum(row['probe_wait_s'] for row in records),
                   initial_residency_load_cost_s=total_initial_load,
                   probe_attempts=sum(row['probe_status'] in ('used', 'timeout', 'queue_timeout') for row in records))
    per_task = {task: _metrics([row for row in records if row['dataset'] == task])
                for task in sorted({row['dataset'] for row in records})}
    per_load = {str(load): _metrics([row for row in records if row['offered_load'] == load])
                for load in sorted({row['offered_load'] for row in records})}
    return records, dict(validation=metrics, per_dataset=per_task, per_load=per_load)


def legacy_probe_diagnosis(dataset, decisions):
    expected = {(n, t) for n, ep in enumerate(dataset['episodes']['validation'])
                for t in range(len(ep['context']))}
    by_key = {(int(row.episode), int(row.step)): int(row.action) for row in decisions.itertuples()}
    if set(by_key) != expected:
        raise ValueError('Source decisions must cover exactly the validation episodes/steps')
    counts = dict(requests=0, confidence_task_eligible=0, resident_when_eligible=0,
                  idle_when_eligible=0, resident_and_idle_when_eligible=0)
    gates = {}
    rows = []
    for ep_id, ep in enumerate(dataset['episodes']['validation']):
        env = RoutingEnvironment(ep, dataset['catalog'])
        while not env.done:
            eligible = bool(ep['probe_eligible'][env.cursor])
            resident = bool(env.jobs and env.jobs[-1]['action'] == dataset['catalog']['probe_index'])
            idle = not any(job['finish_s'] > env.now for job in env.jobs)
            status = env.probe_status()
            gates[status] = gates.get(status, 0) + 1
            counts['requests'] += 1
            counts['confidence_task_eligible'] += eligible
            counts['resident_when_eligible'] += eligible and resident
            counts['idle_when_eligible'] += eligible and idle
            counts['resident_and_idle_when_eligible'] += eligible and idle and resident
            rows.append(dict(episode=ep_id, step=env.cursor, eligible=eligible,
                             resident=resident, idle=idle, gate=status))
            env.maybe_probe()
            env.step(by_key[(ep_id, env.cursor)])
        env.drain()
    return dict(**counts, gates=gates), rows


def run(args):
    started = time.perf_counter()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    for field in ('quality_ridge', 'deadline_softness_s', 'probe_budget_s'):
        if not math.isfinite(config[field]) or config[field] <= 0:
            raise ValueError(f'{field} must be finite and positive')
    torch.set_num_threads(config['cpu_threads'])
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory; existing results are never overwritten')
    original_hash = sha256(args.dataset)
    dataset = torch.load(args.dataset, map_location='cpu', weights_only=True)
    decisions = pd.read_parquet(args.decisions)
    if decisions.duplicated(['episode', 'step']).any():
        raise ValueError('Duplicate source decisions')
    diagnosis, gate_rows = legacy_probe_diagnosis(dataset, decisions)
    print('Legacy probe diagnosis:', json.dumps(diagnosis), flush=True)
    fits = branch_quality_fits(dataset, config['quality_ridge'])
    output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(stage1=fits[0], stage2=fits[1], source_dataset_sha256=original_hash), output/'quality_fits.pt')
    pd.DataFrame(gate_rows).to_csv(output/'legacy_probe_gates.csv', index=False)
    results, placements = {}, {}
    for name, topology in config['topologies'].items():
        nodes = make_nodes(dataset['catalog'], topology)
        placements[name] = nodes
        selected, best = None, -float('inf')
        # Fixed baseline placement/configuration is selected exclusively on train.
        for n, node in enumerate(nodes):
            for action in node['instances']:
                records, _ = replay(dataset, nodes, fits, config, phase='train', probe=False, fixed_target=(n, action))
                reward = float(np.mean([_reward(row, config) for row in records]))
                if reward > best:
                    selected, best = (n, action), reward
        node_fixed, node_best = None, -float('inf')
        for actions in product(*(node['instances'] for node in nodes)):
            rows, _ = replay(dataset, nodes, fits, config, phase='train', probe=False, fixed_per_node=actions)
            reward = float(np.mean([_reward(row, config) for row in rows]))
            if reward > node_best:
                node_fixed, node_best = actions, reward
        on, _ = replay(dataset, nodes, fits, config, phase='train', probe=True)
        off, _ = replay(dataset, nodes, fits, config, phase='train', probe=False)
        policy = {}
        for task in sorted({row['dataset'] for row in on}):
            active = [row for row in on if row['dataset'] == task]
            inactive = [row for row in off if row['dataset'] == task]
            gain = float(np.mean([_reward(row, config) for row in active])
                         - np.mean([_reward(row, config) for row in inactive]))
            count = sum(row['used_probe'] for row in active)
            policy[task] = dict(enabled=count >= 5 and gain > 0., training_reward_gain=gain,
                                training_successful_probes=count)
        variants = dict(full=dict(), no_probe=dict(probe=False), no_queue=dict(ignore_queue=True),
                        legacy_reload=dict(legacy_reload=True),
                        train_selected_static=dict(probe=False, fixed_target=selected),
                        train_selected_per_node=dict(probe=False, fixed_per_node=node_fixed),
                        train_gated_probe=dict(probe_tasks={task for task, item in policy.items() if item['enabled']}))
        results[name] = {}
        for variant, options in variants.items():
            records, report = replay(dataset, nodes, fits, config, phase='validation', **options)
            report['training_selected_target'] = list(selected) if variant == 'train_selected_static' else None
            if variant == 'train_selected_per_node':
                report['training_selected_per_node'] = list(node_fixed)
            if variant == 'train_gated_probe':
                report['training_selected_probe_policy'] = policy
            results[name][variant] = report
            pd.DataFrame(records).to_parquet(output/f'{name}_{variant}.parquet', index=False)
            m = report['validation']
            print(name, variant, 'joint=', round(m['joint_satisfaction_rate'], 5),
                  'probe=', round(m['probe_rate'], 5), 'latency=', round(m['mean_latency_s'], 3), flush=True)
    assert sha256(args.dataset) == original_hash
    report = dict(mode='local_residency_diagnostic_ablations', legacy_probe=diagnosis, results=results,
                  placements=placements, dataset_sha256=original_hash, elapsed_s=time.perf_counter() - started,
                  scope=config['scope'], caveats=[
                      'Causal diagnostic controls, not trained multi-node WMSched or published SOTA.',
                      'Same measured GPU outcomes; node durations scaled by declared virtual compute partitions.',
                      'Zero RTT is an explicit optimistic simulation bound, not a measured network.',
                      'RSSM and GRPO trained on the old topology are not used on the new topology.',
                      'Preloading is billed once per episode; summed resident profile memory is enforced.',
                      'Memory measurements are profiling proxies, not co-resident KV-cache stress measurements.',
                      'Measured controller wall time is reported but not included in simulated request latency.',
                      'Development validation, not independent test or a guaranteed module gain.'])
    (output/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(path), sha256=sha256(path))
        for path in (args.dataset, args.decisions, args.config)], source_dataset_unchanged=True), indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--decisions', required=True)
    parser.add_argument('--config', default='configs/residency_probe_audit.yaml')
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    result = run(args)
    print('Saved local diagnostic ablations; elapsed_s=', round(result['elapsed_s'], 1))


if __name__ == '__main__':
    main()
