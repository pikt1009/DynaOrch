"""Evaluate a rule that selects the risk head using only costed TRAIN reports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch

from .alignment import CONTROL, file_hash, filter_episode, reference_rollout, restore_inputs
from .alignment_report import paired_interval
from .probe_risk_replay import summary


def choose_train_arm(arms):
    if len({item['variant'] for item in arms}) != len(arms):
        raise ValueError('Duplicate TRAIN arm reports')
    accepted=[]
    for item in arms:
        if item['variant'] not in ('compressed','raw') or type(item['train_accepted']) is not bool:
            raise ValueError('Unexpected TRAIN model-selection report')
        if not item['train_accepted']:
            continue
        train=item['train']
        if any(not math.isfinite(train[k]) for k in ('joint','mean_latency_s','probes')):
            raise ValueError('Nonfinite TRAIN selection metrics')
        accepted.append(item)
    if not accepted:
        return None
    best=max(accepted,key=lambda item:(item['train']['joint'],-item['train']['mean_latency_s'],
        -item['train']['probes'],item['variant']=='compressed'))
    return best['variant']


def run(root,replay,output):
    root,replay,output=map(lambda p:Path(p).resolve(),(root,replay,output))
    output.mkdir(parents=True,exist_ok=False); torch.set_num_threads(4)
    report=json.loads((replay/'summary.json').read_text(encoding='utf-8'))
    choices={fold:choose_train_arm([item for item in report['folds'] if item['fold']==fold]) for fold in range(3)}
    # Choices are fixed before loading any outer-E decision table.
    (output/'train_choices.json').write_text(json.dumps(choices,indent=2),encoding='utf-8')
    data,_,bundle=restore_inputs(root,'cpu')
    assignment=dict(zip(map(tuple,bundle['keys']),bundle['assignment']))
    episodes,positions=[],[]
    for number,original in enumerate(data['episodes']['train']):
        ep,selected=filter_episode(original,set(assignment))
        if selected:
            ep['_source_episode']=number; episodes.append(ep);positions.append(selected)
    reference=reference_rollout(data,episodes)
    for row in reference:
        row.update(task=row['dataset'],request=row['request_id'],
            source_episode=episodes[row['episode']]['_source_episode'],
            source_cursor=positions[row['episode']][row['step']])
    tables={variant:pd.read_parquet(replay/f'{variant}_evaluation.parquet') for variant in ('compressed','raw')}
    chosen=[]
    for fold,variant in choices.items():
        if variant is None:
            chosen.extend(dict(row,fold=fold,selected_variant='reference') for row in reference
                if assignment[(row['task'],row['request'])]==fold)
        else:
            chosen.extend(dict(row,selected_variant=variant) for row in tables[variant].loc[
                tables[variant].fold==fold].to_dict('records'))
    left,right=pd.DataFrame(chosen),pd.DataFrame(reference)
    quality={task:paired_interval(left.loc[left.task==task],right.loc[right.task==task],'quality')
        for task in ('gsm8k','mbpp')}
    joint=paired_interval(left,right,'joint_satisfied')
    if file_hash(root/CONTROL[0])!=CONTROL[1]:
        raise ValueError('Old frozen control changed')
    old_joint=paired_interval(left,pd.read_parquet(root/CONTROL[0]),'joint_satisfied')
    result=dict(protocol='costed_train_selected_probe_risk_v1',choices=choices,
        metrics=summary(chosen),reference=summary(reference),per_task_quality_deltas=quality,
        joint_vs_reference=joint,joint_vs_old_actor=old_joint,
        replay_summary_sha256=file_hash(replay/'summary.json'),
        consumed_evaluation_sha256={name:file_hash(replay/f'{name}_evaluation.parquet') for name in tables},
        selector_sha256=file_hash(__file__),gpu_training_ready=False,original_reserved_scored=False)
    result['qualified']=bool(any(variant is not None for variant in choices.values())
        and all(value['sum']>=0 and value['ci95'][0]>=0 for value in quality.values())
        and joint['ci95'][0]>0 and old_joint['ci95'][0]>0)
    left.to_parquet(output/'evaluation.parquet',index=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--replay',required=True)
    parser.add_argument('--out-dir',required=True)
    args=parser.parse_args();run(args.root,args.replay,args.out_dir)
