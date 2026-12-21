"""Bind measured RSVQA-LR profiles to the existing fixed-residency trainer."""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from wmsched_llm.multinode.prepare import build_dataset
from wmsched_llm.world_model.replay import sha256


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


COUNT_LABELS = ('0', 'between 0 and 10', 'between 10 and 100', 'between 100 and 1000', 'more than 1000')

def normalize(answer):
    return ' '.join(str(answer).strip().lower().rstrip('.').split())

def count_label(answer):
    answer = normalize(answer)
    if answer in COUNT_LABELS:
        return answer
    if not re.fullmatch('[0-9]+', answer):
        return None
    number = int(answer)
    if number == 0:
        return '0'
    if number <= 10:
        return COUNT_LABELS[1]
    if number <= 100:
        return COUNT_LABELS[2]
    if number <= 1000:
        return COUNT_LABELS[3]
    return COUNT_LABELS[4]

def correct(row, model):
    normalize_answer = count_label if row["question_type"] == "count" else normalize
    answer = normalize_answer(row["profiles"][model]["response"])
    return float(answer is not None and answer == normalize_answer(row["reference"]))


def episode(rows, arrivals, metadata, output_prior, load):
    context = torch.zeros(len(rows), 17)
    context[:, 6] = 2
    context[:, 12:17] = 0.2
    for index, (row, arrival) in enumerate(zip(rows, arrivals, strict=True)):
        token_count = metadata[row['request_id']]['input_tokens']
        context[index, 7:10] = torch.tensor([token_count / 128, output_prior[row['question_type']] / 128,
                                             arrival['deadline_s']])
    actual = [row['arrival_s'] for row in arrivals]
    actual.append(actual[-1] + (actual[-1] - actual[-2]))
    latencies = torch.tensor([[row['profiles'][model]['request_s'] for model in ('2b', '4b')] for row in rows])
    correctness = torch.tensor([[correct(row, model)
                                 for model in ('2b', '4b')] for row in rows])
    return dict(context=context, arrivals=torch.tensor(actual, dtype=torch.float64),
                inference_s=latencies, quality=correctness, datasets=['rsvqa_lr'] * len(rows),
                request_ids=[row['request_id'] for row in rows], stage2_probabilities=context[:, 12:17].clone(),
                probe_latency_s=torch.zeros(len(rows)), probe_eligible=torch.zeros(len(rows), dtype=torch.bool),
                offered_load=load, private_requests=[False] * len(rows))


def main():
    torch.set_num_threads(2)
    pair_file = Path('visual_profile_pairs.json')
    document = json.loads(pair_file.read_text())
    sources = {name: Path(value) for name, value in document['sources'].items()}
    fit = [row for row in document['train'] if row['profile_group'] == 'fit']
    calibration = [row for row in document['train'] if row['profile_group'] == 'calibration']
    check = {row['request_id']: row for row in document['validation_queue']}
    splits = [fit, calibration, list(check.values())]
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            for field in ('request_id', 'image_sha256'):
                if {row[field] for row in left} & {row[field] for row in right}:
                    raise ValueError(f'Split leakage in {field}')
    fit_ids = {row['request_id'] for row in fit}
    metadata = {row['request_id']: row for row in read_jsonl(sources['train'] / 'observations.jsonl')
                if row['model_key'] == '2b'}
    training_lengths = defaultdict(list)
    for key, row in metadata.items():
        if key in fit_ids:
            training_lengths[row['question_type']].append(row['output_tokens'])
    output_prior = {key: sum(values) / len(values) for key, values in training_lengths.items()}
    traces = {}
    unique_traces = set()
    for path in sorted(sources['queue'].glob('*_fifo/arrivals.json')):
        arrivals = json.loads(path.read_text())
        load = path.parent.name.split('_')[2]
        signature = tuple((row['request_id'], row['arrival_s'], row['deadline_s']) for row in arrivals)
        if signature not in unique_traces:
            unique_traces.add(signature)
            traces[path.parent.name] = (load, arrivals)
    if not traces:
        raise ValueError('Existing queue traces are required')
    cadences = {}
    for load, arrivals in traces.values():
        cadences.setdefault(load, arrivals[:20])

    def training_episodes(rows, seed):
        rows = list(rows)
        random.Random(seed).shuffle(rows)
        assert len(rows) % 20 == 0
        return [episode(rows[start:start + 20], schedule, metadata, output_prior, load)
                for load, schedule in sorted(cadences.items()) for start in range(0, len(rows), 20)]

    train_summary = json.loads((sources['train'] / 'summary.json').read_text())
    evaluation_4b = json.loads((sources['vl4b_val'] / 'summary.json').read_text())
    evaluation_2b = json.loads((sources['vl2b_val'] / 'summary.json').read_text())
    registry = [evaluation_2b['model_id'], evaluation_4b['model_id']]
    memory = torch.tensor([item['peak_reserved_mib'] for item in (evaluation_2b, evaluation_4b)])
    budget = float(train_summary['run_state']['snapshots']['before_load']['total_mib'])
    catalog = dict(registry=registry, memory_mb=memory, memory_budget_mb=budget, load_s=torch.zeros(2),
                   switch_s=torch.zeros(2), probe_index=None, max_probe_fraction=0., task_codes={2: 'rsvqa_lr'})
    config = yaml.safe_load(Path('/root/autodl-tmp/WMSched-LLM/configs/multinode_stage1.yaml').read_text())
    config.pop('source_replay_sha256', None)
    config.update(cpu_threads=2, probe_tasks=[], privacy_fraction=0., decision_cost_s=0.,
                  trusted_node_ids=['vision2b', 'vision4b'])
    config['placement'] = [dict(id=node, instances=[model], memory_budget_mb=budget / 2,
                                service_multiplier=1., network_rtt_s=0., probe_access=False)
                           for node, model in zip(config['trusted_node_ids'], registry, strict=True)]
    # These are two logical FIFO replicas replaying isolated measurements.
    # The placement maps both replicas to the public visual cohort.
    source = dict(catalog=catalog, episodes=dict(train=training_episodes(fit, 2026),
                                                  validation=training_episodes(calibration, 2027)),
                  provenance=dict(source_profile_sha256=sha256(pair_file),
                                  source_split_sizes=[len(fit), len(calibration), len(check)],
                                  visual_scope='paired single-GPU service profiles, two logical FIFO replicas',
                                  visual_feature_scope='processor input tokens, fit-only length prior; no visual probe',
                                  quality='deterministic benchmark correctness with official count bins'))
    data, audit = build_dataset(source, config)
    visual_metadata = {row['request_id']: row for row in read_jsonl(sources['vl2b_val'] / 'responses.jsonl')
                       if row['request_id'] in check}
    evaluation = {name: episode([check[row['request_id']] for row in arrivals], arrivals,
                                visual_metadata, output_prior, load)
                  for name, (load, arrivals) in traces.items()}
    torch.save(data, 'visual42_official_replay.pt')
    torch.save(evaluation, 'visual42_official_eval_traces.pt')
    Path('visual42_official_config.yaml').write_text(yaml.safe_dump(config))
    print(json.dumps(dict(splits=source['provenance']['source_split_sizes'], model_ids=registry,
                          cost_profiles_memory_mib=memory.tolist(), train_events=len(audit), traces=len(evaluation),
                          arrivals=sum(len(ep['request_ids']) for ep in evaluation.values()),
                          contract_sha256=data['contract_hash'])))


if __name__ == '__main__':
    main()
