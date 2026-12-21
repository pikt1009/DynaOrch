"""Prepare, train and restore the opt-in paired-risk GRPO research experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import torch

from .alignment import (CONTROL,PINS,_plain,file_hash,filter_episode,reference_rollout,
    restore_inputs,training_view)
from .alignment_report import paired_interval
from .predictor import FrozenNodePredictor
from .probe_risk import NumericRisk
from .probe_risk_experiment import observable_bank
from .probe_risk_grpo import DEFAULTS,RiskController,fit_policy,restore_actor
from .probe_risk_replay import summary
from .probe_risk_runtime import PostProbeRisk,risk_rollout
from .probe_risk_select import choose_train_arm
from .session import digest
from ..world_model.features import RunningNormalizer


PROTOCOL='paired_risk_grpo_initializer_v1'


def binding(artifact):
    return digest(_plain({k:v for k,v in artifact.items() if k!='binding'}))


def validate_partition(artifact):
    ordered=list(map(tuple,artifact['keys']))
    reserved=list(map(tuple,artifact['reserved_keys']))
    assignments=artifact['assignment']
    folds=artifact['folds']
    if (len(ordered)!=1123 or len(set(ordered))!=1123 or len(reserved)!=280
            or len(set(reserved))!=280 or set(ordered)&set(reserved)
            or len(assignments)!=len(ordered)
            or any(type(value) is not int or value not in (0,1,2) for value in assignments)
            or set(assignments)!={0,1,2} or len(folds)!=3
            or sorted(item['number'] for item in folds)!=[0,1,2]
            or any(item['variant'] not in ('compressed','raw') for item in folds)):
        raise ValueError('Development/reserved partition changed')


def prepare(root,signal_dir,replay_dir,output):
    root,signal_dir,replay_dir,output=map(lambda p:Path(p).resolve(),(root,signal_dir,replay_dir,output))
    if output.exists():
        raise FileExistsError(output)
    data,restored,bundle=restore_inputs(root,'cpu')
    signal=json.loads((signal_dir/'signal_summary.json').read_text(encoding='utf-8'))
    replay=json.loads((replay_dir/'summary.json').read_text(encoding='utf-8'))
    if replay['protocol']['signal_summary_sha256']!=file_hash(signal_dir/'signal_summary.json'):
        raise ValueError('TRAIN reports and risk models belong to different experiments')
    plan_path=root/'analysis/relative_quality_calibration_20261026_v1/development_run_03/locked_plan.json'
    if file_hash(plan_path)!=bundle['locked_plan_sha256']:
        raise ValueError('Locked fold plan changed')
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    folds=[]
    for number in range(3):
        variant=choose_train_arm([row for row in replay['folds'] if row['fold']==number])
        if variant is None:
            raise ValueError('This GRPO initializer requires a TRAIN-qualified risk arm in each fold')
        path=signal_dir/f'fold_{number}_{variant}.json'
        match=[row for row in signal['folds'] if row['fold']==number and row['variant']==variant]
        if len(match)!=1 or file_hash(path)!=match[0]['model_sha256']:
            raise ValueError('Selected TRAIN head changed')
        head=json.loads(path.read_text(encoding='utf-8'))
        folds.append(dict(number=number,variant=variant,head_state=head['head'],
            cutoffs={task:value['cutoff'] for task,value in head['selections'].items()},
            source_head_sha256=file_hash(path)))
    if file_hash(root/CONTROL[0])!=CONTROL[1]:
        raise ValueError('Frozen control changed')
    control=pd.read_parquet(root/CONTROL[0])
    old=control[['task','request','source_episode','source_cursor','quality','joint_satisfied']]
    artifact=dict(protocol=PROTOCOL,keys=bundle['keys'],assignment=bundle['assignment'],
        reserved_keys=plan['reserved_keys'],folds=folds,
        dataset_path=PINS['dataset'][0],dataset_sha256=PINS['dataset'][1],
        predictor_path=PINS['predictor'][0],predictor_sha256=PINS['predictor'][1],
        raw_probe_path='artifacts/difficulty/probes/train.parquet',
        raw_probe_sha256=signal['protocol']['raw_probe_sha256'],
        normalizer={key:getattr(restored['normalizer'],key).detach().cpu().clone() for key in ('mean','std')},
        control_records=json.loads(old.to_json(orient='records')),
        source_plan_sha256=file_hash(plan_path),source_replay_report_sha256=file_hash(replay_dir/'summary.json'),
        selection='costed TRAIN only; outer-E values excluded from head choice',
        defaults=DEFAULTS,quality_floor='strict per-task same-stream zero-drop',deployable=False)
    validate_partition(artifact)
    artifact['binding']=binding(artifact)
    output.parent.mkdir(parents=True,exist_ok=True);torch.save(artifact,output)
    print(json.dumps(dict(path=str(output),sha256=file_hash(output),choices=[f['variant'] for f in folds],
        deployable=False),indent=2),flush=True)
    return artifact


def load_inputs(root,path,device):
    root,path=Path(root).resolve(),Path(path).resolve()
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU substitution')
    artifact=torch.load(path,weights_only=True,map_location='cpu')
    if artifact.get('protocol')!=PROTOCOL or artifact.get('binding')!=binding(artifact):
        raise ValueError('Paired-risk initializer binding mismatch')
    validate_partition(artifact)
    for name in ('dataset','predictor','raw_probe'):
        source=(root/artifact[name+'_path']).resolve()
        if not source.is_relative_to(root):
            raise ValueError('Paired-risk input path escaped project root')
        if file_hash(source)!=artifact[name+'_sha256']:
            raise ValueError('Paired-risk source changed: '+name)
    data=torch.load(root/artifact['dataset_path'],weights_only=True,map_location='cpu')
    predictor=FrozenNodePredictor(data,artifact['dataset_sha256'],root/artifact['predictor_path'],device)
    normalizer=RunningNormalizer(len(data['state_names']))
    normalizer.mean=artifact['normalizer']['mean'].clone();normalizer.std=artifact['normalizer']['std'].clone()
    if (normalizer.mean.shape!=(len(data['state_names']),) or normalizer.std.shape!=normalizer.mean.shape
            or not torch.isfinite(normalizer.mean).all() or not torch.isfinite(normalizer.std).all()
            or (normalizer.std<=0).any()):
        raise ValueError('Invalid frozen policy normalization')
    keys,reserved=set(map(tuple,artifact['keys'])),set(map(tuple,artifact['reserved_keys']))
    if len(keys)!=1123 or len(reserved)!=280 or keys&reserved:
        raise ValueError('Development/reserved partition changed')
    bank=observable_bank(data,predictor,keys,pd.read_parquet(root/artifact['raw_probe_path']))
    return artifact,data,dict(predictor=predictor,normalizer=normalizer),bank


def run(args):
    began=time.perf_counter();root=Path(args.root).resolve();out=Path(args.out_dir).resolve()
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    artifact,data,restored,bank=load_inputs(root,args.initializer,args.device)
    config=dict(DEFAULTS,epochs=args.epochs)
    if getattr(args,'grouping','trajectory_position')!='trajectory_position':
        config.update(grouping=args.grouping,decision_groups_per_epoch=4)
    assignment=dict(zip(map(tuple,artifact['keys']),artifact['assignment']));keys=set(assignment)
    episodes,positions=[],[]
    for number,original in enumerate(data['episodes']['train']):
        ep,selected=filter_episode(original,keys)
        if selected:
            ep['_source_episode']=number;episodes.append(ep);positions.append(selected)
    reference=reference_rollout(data,episodes)
    for row in reference:
        row.update(task=row['dataset'],request=row['request_id'],source_episode=episodes[row['episode']]['_source_episode'],
            source_cursor=positions[row['episode']][row['step']])
    (out/'protocol.json').write_text(json.dumps(dict(protocol=PROTOCOL,config=config,
        initializer_sha256=file_hash(args.initializer),device=args.device,
        mode='frozen_restore' if args.evaluate_only else 'TRAIN_only_GRPO',
        reserved_scored=False),indent=2),encoding='utf-8')
    records={name:[] for name in ('grpo','initializer')};fold_reports=[]
    for item in artifact['folds']:
        number=item['number'];folder=out/f'fold_{number}';folder.mkdir()
        training={key for key in keys if assignment[key]!=number}
        view=training_view(data,training,keys-training|set(map(tuple,artifact['reserved_keys'])))
        scorer=PostProbeRisk(bank,NumericRisk.from_state(item['head_state']),item['variant'])
        if args.evaluate_only:
            if not args.checkpoint_dir:
                raise ValueError('Frozen restore requires --checkpoint-dir')
            saved=torch.load(Path(args.checkpoint_dir)/f'fold_{number}'/'best.pt',weights_only=True,map_location='cpu')
            if saved['metadata'].get('initializer_binding')!=artifact['binding'] or set(map(tuple,saved['training_keys']))!=training:
                raise ValueError('Frozen actor/initializer/TRAIN split mismatch')
            actor=restore_actor(saved,data,restored,scorer,item['cutoffs'],args.device)
            torch.save(saved,folder/'best.pt')
        else:
            actor,saved,_=fit_policy(view,restored,scorer,item['cutoffs'],config,folder,args.device,
                metadata=dict(initializer_binding=artifact['binding'],fold=number,variant=item['variant']))
        restored_actor=restore_actor(torch.load(folder/'best.pt',weights_only=True,map_location='cpu'),
            data,restored,scorer,item['cutoffs'],args.device)
        controller=RiskController(actor,restored['normalizer'],sampling=False,seed=config['seed'],epsilon=0.)
        trained=risk_rollout(data,episodes,restored['predictor'],scorer,item['cutoffs'],controller=controller)
        fresh_controller=RiskController(restored_actor,restored['normalizer'],sampling=False,seed=config['seed'],epsilon=0.)
        frozen=risk_rollout(data,episodes,restored['predictor'],scorer,item['cutoffs'],controller=fresh_controller)
        fields=('joint_action','probe_status','used_probe','probe_s','latency_s','quality','joint_satisfied')
        match=len(trained)==len(frozen) and all(all(a[k]==b[k] for k in fields) for a,b in zip(trained,frozen))
        if not match:
            raise ValueError('Frozen paired-risk decisions/queues do not reproduce')
        initializer=risk_rollout(data,episodes,restored['predictor'],scorer,item['cutoffs'])
        for method,rows in (('grpo',trained),('initializer',initializer)):
            for row in rows:
                row.update(source_episode=episodes[row['episode']]['_source_episode'],
                    source_cursor=positions[row['episode']][row['step']],fold=number,method=method)
                if assignment[(row['task'],row['request'])]==number:
                    records[method].append(row)
        report=dict(fold=number,variant=item['variant'],best_epoch=saved['best_epoch'],
            training_elapsed_s=saved['training_elapsed_s'],optimizer_steps=saved['optimizer_steps'],
            initialization_matches=saved['initialization_matches'],frozen_decisions_match=match,
            best_training_quality=saved['best_training_quality'])
        fold_reports.append(report);print(json.dumps(report),flush=True)
    right=pd.DataFrame(reference);old=pd.DataFrame(artifact['control_records']);results={}
    for name,rows in records.items():
        left=pd.DataFrame(rows)
        quality={task:paired_interval(left.loc[left.task==task],right.loc[right.task==task],'quality')
            for task in ('gsm8k','mbpp')}
        joint=paired_interval(left,right,'joint_satisfied');old_joint=paired_interval(left,old,'joint_satisfied')
        results[name]=dict(metrics=summary(rows),per_task_quality_deltas=quality,
            joint_vs_reference=joint,joint_vs_old_actor=old_joint,
            point_quality_pass=all(value['sum']>=0 for value in quality.values()),
            uncertainty_quality_pass=all(value['ci95'][0]>=0 for value in quality.values()))
        results[name]['qualified']=bool(results[name]['point_quality_pass'] and results[name]['uncertainty_quality_pass']
            and joint['ci95'][0]>0 and old_joint['ci95'][0]>0)
        left.to_parquet(out/f'{name}_evaluation.parquet',index=False)
    result=dict(protocol=PROTOCOL,results=results,folds=fold_reports,reference=summary(reference),
        elapsed_s=time.perf_counter()-began,mode='frozen_restore' if args.evaluate_only else 'TRAIN_only_GRPO',
        weights_updated=not args.evaluate_only and any(row['optimizer_steps']>0 for row in fold_reports),
        selected_trained_folds=sum(row['best_epoch']>0 for row in fold_reports),
        original_reserved_scored=False,device=args.device,
        gpu_training_ready=False,qualified=results['grpo']['qualified'],
        limitations=['conditional development experiment','historical upstream exposure',
            'logical nodes','controller time measured but excluded from service clock'])
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--initializer')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--epochs',type=int,default=8);parser.add_argument('--out-dir')
    parser.add_argument('--grouping',choices=['trajectory_position','shared_prefix'],default='trajectory_position')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--evaluate-only',action='store_true');parser.add_argument('--checkpoint-dir')
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--signal-dir')
    parser.add_argument('--replay-dir');parser.add_argument('--out-path')
    args=parser.parse_args()
    if args.preflight:
        if not args.initializer:
            parser.error('--preflight requires --initializer')
        began=time.perf_counter()
        artifact,_,_,_=load_inputs(args.root,args.initializer,args.device)
        print(json.dumps(dict(preflight_passed=True,device=args.device,
            development_requests=len(artifact['keys']),reserved_unscored=len(artifact['reserved_keys']),
            choices=[item['variant'] for item in artifact['folds']],
            elapsed_s=time.perf_counter()-began),indent=2),flush=True)
    elif args.prepare:
        if not all((args.signal_dir,args.replay_dir,args.out_path)):
            parser.error('--prepare requires --signal-dir --replay-dir --out-path')
        prepare(args.root,args.signal_dir,args.replay_dir,args.out_path)
    else:
        if not args.initializer or not args.out_dir:
            parser.error('training/restore requires --initializer --out-dir')
        run(args)
