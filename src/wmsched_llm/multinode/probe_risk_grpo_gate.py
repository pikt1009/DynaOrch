"""Fixed-budget TRAIN-only gate before any development evaluation."""
import argparse
import json
from pathlib import Path
import time

import torch

from wmsched_llm.multinode.alignment import training_view
from wmsched_llm.multinode.probe_risk import NumericRisk
from wmsched_llm.multinode.probe_risk_grpo import DEFAULTS,RiskController,fit_policy,restore_actor
from wmsched_llm.multinode.probe_risk_runtime import PostProbeRisk,risk_rollout
from wmsched_llm.multinode.probe_risk_train import load_inputs


def run(args):
    began=time.perf_counter();torch.set_num_threads(4)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=False)
    artifact,data,restored,bank=load_inputs(args.root,args.initializer,args.device)
    assignments=dict(zip(map(tuple,artifact['keys']),artifact['assignment']))
    training={key for key,fold in assignments.items() if fold!=args.fold}
    view=training_view(data,training,set(assignments)-training | set(map(tuple,artifact['reserved_keys'])))
    item=next(row for row in artifact['folds'] if row['number']==args.fold)
    scorer=PostProbeRisk(bank,NumericRisk.from_state(item['head_state']),item['variant'])
    config=dict(DEFAULTS,epochs=getattr(args,'epochs',8),grouping='shared_prefix',decision_groups_per_epoch=4)
    protocol=dict(mode='TRAIN_only_shared_prefix_gate',fold=args.fold,config=config,
        reserved_scored=False,development_scored=False,training_keys=sorted(training))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    warmstart=(torch.load(args.warmstart,weights_only=True,map_location='cpu')
        if getattr(args,'warmstart',None) else None)
    actor,saved,history=fit_policy(view,restored,scorer,item['cutoffs'],config,out/'policy',args.device,
        metadata=dict(initializer_binding=artifact['binding'],fold=args.fold,variant=item['variant']),warmstart=warmstart)
    fresh=restore_actor(torch.load(out/'policy/best.pt',weights_only=True,map_location='cpu'),
        view,restored,scorer,item['cutoffs'],args.device)
    tables=[]
    for model in (actor,fresh):
        controller=RiskController(model,restored['normalizer'],sampling=False,seed=config['seed'],epsilon=0.)
        tables.append(risk_rollout(view,view['episodes']['train'],restored['predictor'],
            scorer,item['cutoffs'],controller=controller))
    fields=('joint_action','probe_status','used_probe','probe_s','quality','latency_s')
    match=len(tables[0])==len(tables[1]) and all(all(a[key]==b[key] for key in fields)
        for a,b in zip(*tables))
    assert match
    result=dict(mode=protocol['mode'],fold=args.fold,best_epoch=saved['best_epoch'],
        selected_stage=saved.get('selected_stage','risk_initializer' if saved['best_epoch']==0 else 'grpo'),
        initial_train=history[0],selected_train=history[saved['best_epoch']],
        frozen_decisions_match=match,development_scored=False,reserved_scored=False,
        progress_gate=saved['best_epoch']>0 and history[saved['best_epoch']]['quality']['satisfied'],
        elapsed_s=time.perf_counter()-began)
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--initializer',required=True)
    parser.add_argument('--fold',type=int,default=0);parser.add_argument('--device',default='cpu')
    parser.add_argument('--warmstart');parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--out-dir',required=True)
    run(parser.parse_args())
