"""Replay a frozen profiled HybridFlow DAG on the common logical FIFO endpoints."""
import argparse
import heapq
import json
import math
from pathlib import Path
from collections import defaultdict

import pandas as pd

from best_route_replay import gsm_answers, json_rows
from matched_text import summary
from wmsched_llm.evaluation.task_evaluators import evaluate_gsm8k
from wmsched_llm.multinode.full_dispatch_experiment import load


def validated_profiles(path, expected):
    rows = json_rows(path)
    profiles = {row['request_id']: row for row in rows}
    if len(profiles) != len(rows) or set(profiles) != expected:
        raise ValueError('HybridFlow must have one terminal profile per matched request')
    for parent in rows:
        stages = parent.get('steps', [])
        stage_ids = set()
        for stage in stages:
            if stage['id'] in stage_ids or not set(stage['parents']).issubset(stage_ids):
                raise ValueError('Invalid or unordered dependency graph')
            stage_ids.add(stage['id'])
        if parent['status'] == 'completed' and (not stages or not parent.get('summary')):
            raise ValueError('Completed profiles require subtasks and summarization')
    return profiles


def replay_episode(requests, profiles, placement, capacities, initial, answers):
    dispatch, sequence = [], 0
    finished = {}
    free = list(initial)
    cpu_free = 0.
    parents = {}
    model_starts = defaultdict(int)

    def schedule(at, parent, kind, stage=None):
        nonlocal sequence
        heapq.heappush(dispatch, (at, sequence, parent, kind, stage))
        sequence += 1

    def serve(at, parent, stage):
        node = placement[stage['model']]
        if node != 0 and bool(parents[parent]['row']['private_request']):
            raise ValueError('Private parent uses an unauthorized endpoint')
        service = (stage['generation_s'] + stage.get('prepare_s', 0.)) * capacities[node]
        if not math.isfinite(service) or service < 0:
            raise ValueError('Invalid measured service time')
        ready = max(at, free[node])
        free[node] = ready + service
        model_starts[stage['model']] += 1
        return free[node]

    for key, row in enumerate(requests):
        profile = profiles[row['request_id']]
        parents[key] = dict(row=row, profile=profile, ready={}, pending={s['id']: s for s in profile.get('steps', [])})
        schedule(float(row['arrival_s']), key, 'arrival')
    while dispatch:
        at, _, key, kind, stage = heapq.heappop(dispatch)
        parent = parents[key]
        profile, row = parent['profile'], parent['row']
        if kind == 'arrival':
            time = serve(at, key, profile['planner'])
            schedule(time, key, 'planner_done')
            continue
        if kind == 'stage_dispatch':
            time = serve(at, key, stage)
            schedule(time, key, 'stage_done', stage)
            continue
        if kind == 'stage_done':
            parent['ready'][stage['id']] = at
        if kind in ('planner_done', 'stage_done'):
            if parent['pending']:
                unlocked = [s for s in parent['pending'].values() if set(s['parents']).issubset(parent['ready'])]
                for s in unlocked:
                    cpu_free = max(cpu_free, at) + s['decision_s']
                    schedule(cpu_free, key, 'stage_dispatch', s)
                    del parent['pending'][s['id']]
            if len(parent['ready']) == len(profile.get('steps', [])):
                if profile['status'] == 'completed':
                    schedule(serve(at, key, profile['summary']), key, 'terminal')
                else:
                    schedule(at, key, 'terminal')
            continue
        if kind != 'terminal' or key in finished:
            raise ValueError('Invalid or duplicate parent terminal event')
        answer = profile.get('response', '')
        quality = int(profile['status'] == 'completed' and evaluate_gsm8k(answer, answers[row['request_id']]))
        latency = at - row['arrival_s']
        keys = ['episode', 'step', 'dataset', 'request_id', 'arrival_s', 'deadline_s']
        finished[key] = dict({name: row[name] for name in keys}, finish_s=at, terminal_status=profile['status'],
                             quality=quality, latency_s=latency, joint_satisfied=int(quality and latency <= row['deadline_s']),
                             rejected=False)
    if len(finished) != len(requests):
        raise ValueError('Every offered parent must have a terminal event')
    return [finished[key] for key in range(len(requests))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    folder = args.folder
    if args.smoke:
        profile = json_rows(folder / 'hybrid_cpu_smoke.jsonl')[0]
        answers = gsm_answers()
        base = dict(episode=0, dataset='gsm8k', request_id=profile['request_id'],
                    deadline_s=15., private_request=False)
        reference = [dict(base,step=0,arrival_s=0.), dict(base,step=1,arrival_s=0.)]
        rows = replay_episode(reference,{profile['request_id']:profile},
                              {'Qwen3-0.6B':0,'Qwen3-1.7B':0,'Qwen3-8B':1},
                              [2.,2.],[0.,0.],answers)
        assert len(rows)==2 and rows[1]['latency_s']>rows[0]['latency_s']>0
        private = dict(reference[0], private_request=True)
        try:
            replay_episode([private],{profile['request_id']:profile},
                           {'Qwen3-0.6B':0,'Qwen3-1.7B':0,'Qwen3-8B':1},
                           [2.,2.],[0.,0.],answers)
        except ValueError as exc:
            assert 'unauthorized' in str(exc)
        else:
            raise AssertionError('Expected placement guard to block private cloud dispatch')
        print('Two-parent FIFO replay, dependencies, terminal accounting and privacy guard passed')
        return
    reference = pd.read_parquet(folder / 'hybrid_subset_analytic.parquet')
    profiles = validated_profiles(folder/'hybrid_parent_profiles.jsonl', set(reference.request_id))
    _, _, replay, _, _ = load('.', 'artifacts/multinode/full_dispatch_inputs_20261028.pt', 'cpu')
    catalog, nodes = replay['catalog'], replay['nodes']
    aliases = {'Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-8B'}
    placement = {alias: i for i, node in enumerate(nodes) for index in node['instances']
                 for alias in aliases if f'Qwen-{alias}_bf16_' in catalog['registry'][index]}
    if set(placement) != aliases or any(node['network_rtt_s'] != 0 for node in nodes):
        raise ValueError('Unexpected shared node placement or nonzero delay contract')
    capacities = [node['service_multiplier'] for node in nodes]
    initial = [float(catalog['load_s'][node['instances']].sum()) for node in nodes]
    answers = gsm_answers()
    output = pd.DataFrame([row for _, episode in reference.groupby('episode', sort=False)
                           for row in replay_episode(episode.to_dict('records'), profiles, placement,
                                                     capacities, initial, answers)])
    report = summary(output, reference)
    report.update(scope='measured_frozen_hybridflow_dag_replay', paper_qualified=False,
                  parent_status_counts={key:int(value) for key,value in output.terminal_status.value_counts().items()})
    output.to_parquet(folder/'hybridflow_adapted.parquet',index=False)
    (folder/'hybridflow_adapted_metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
