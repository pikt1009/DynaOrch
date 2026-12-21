"""Apply the frozen visual policy to the disjoint official test cohort."""
import argparse
import json
from pathlib import Path
import tarfile

import pandas as pd
import torch

from matched_text import summary
from visual42_official_prepare import episode
from visual42_replay import METHODS, VisualRouter, replay
from wmsched_llm.routing.grpo import GRPORouter


ROOT = Path('/root/autodl-tmp/wmsched_formal_inputs_parent_T5LpjQ/inputs')
GOLD = Path('/root/autodl-tmp/wmsched_formal_scoring_refs_20261109_W3QAPY.tar.gz')


def test_inputs():
    raw = json.loads((ROOT / 'requests.json').read_text())
    cohort = {r['request_id']: r for r in raw if r['split'] == 'test' and r['request_id'].startswith('rsvqa_lr_test_')}
    with tarfile.open(GOLD) as tar:
        questions = {r['id']: r for r in json.load(tar.extractfile('LR_split_test_questions.json'))['questions'] if r['active']}
        answers = {r['id']: r for r in json.load(tar.extractfile('LR_split_test_answers.json'))['answers'] if r['active']}
    for key, row in cohort.items():
        q = questions[int(key.rsplit('_', 1)[1])]
        assert row['prompt'] == q['question'] and row['question_type'] == q['type'] and str(row['image_id']) == str(q['img_id'])
        labels = [answers[index]['answer'] for index in q['answers_ids'] if answers[index]['question_id'] == q['id']]
        assert len(set(labels)) == 1
        row['reference'] = labels[0]
    plan = json.loads((ROOT/'plan.json').read_text())
    locked = [(arm, [r for r in arm['arrivals'] if r['request_id'] in cohort])
              for arm in plan if arm['method'] == 'fifo']
    assert len(cohort) == 80 and len(locked) == 6
    assert all(len(rows) >= 2 for _, rows in locked)
    assert {r['request_id'] for _, rows in locked for r in rows} == set(cohort)
    return cohort, locked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cohort, locked = test_inputs()
    if args.check_inputs:
        print('Independent requests',len(cohort),'traces',len(locked),'offered arrivals',sum(len(rows) for _,rows in locked))
        return
    profiles = {}
    with Path('visual42_test_profiles.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['request_id'], row['model_key']
            if key in profiles:
                raise ValueError('Duplicate test profile')
            profiles[key] = row
    if set(profiles) != {(key, model) for key in cohort for model in ('2b','4b')}:
        raise ValueError('Incomplete paired test profiles')
    for key, row in cohort.items():
        row['profiles'] = {model: profiles[key, model] for model in ('2b', '4b')}
    pairs = json.loads(Path('visual_profile_pairs.json').read_text())
    training_ids = {r['request_id'] for r in pairs['train'] if r['profile_group'] == 'fit'}
    raw_fit = Path(pairs['sources']['train']) / 'observations.jsonl'
    lengths = {}
    with raw_fit.open() as handle:
        for record in map(json.loads, handle):
            if record['model_key'] == '2b' and record['request_id'] in training_ids:
                lengths.setdefault(record['question_type'], []).append(record['output_tokens'])
    prior = {kind: sum(values)/len(values) for kind, values in lengths.items()}
    metadata = {key: profiles[key, '2b'] for key in cohort}
    traces = {arm['arm_id']: episode([cohort[r['request_id']] for r in rows], rows, metadata, prior, arm['nominal_rho'])
              for arm, rows in locked}
    replay_path = Path('visual42_official_replay.pt')
    data = torch.load(replay_path, weights_only=True)
    router = VisualRouter(data, replay_path, Path('visual42_residual/best.pt'))
    train = data['batches']['train']['state'].flatten(0, 1)
    router.state_mean, router.state_std = train.mean(0), train.std(0).clamp_min(1e-4)
    router.training_intervals = torch.cat([e['arrivals'][:-1].diff().float() for e in data['episodes']['train']])
    width = len(data['state_names']) + router.model.model.hidden_dim + router.model.model.latent_dim
    router.actor = GRPORouter(width, len(data['actions']), hidden_dim=32)
    router.actor.load_state_dict(torch.load('visual42_grpo.pt', weights_only=True))
    router.actor.eval().requires_grad_(False)
    output = [replay(data, traces, router, method) for method in METHODS]
    records = [dict(method=m, load=load, **summary(rows[select], output[0][select]), paper_qualified=False)
               for m, rows in zip(METHODS,output,strict=True)
               for load, select in [('all',rows.load.notna()), *[(level,rows.load==level) for level in sorted(rows.load.unique())]]]
    pd.concat(output).to_parquet('visual42_test_decisions.parquet',index=False)
    pd.DataFrame(records).to_csv('visual42_test_metrics.csv',index=False)
    print('Verified metrics rows',len(records))


if __name__=='__main__':
    main()
