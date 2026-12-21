"""Select a same-actor warmstart only through constrained TRAIN queue replay."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from wmsched_llm.multinode.alignment import _plain,file_hash,reference_rollout,training_view
from wmsched_llm.multinode.probe_risk import NumericRisk
from wmsched_llm.multinode.probe_risk_grpo import DEFAULTS as ACTOR_CONFIG
from wmsched_llm.multinode.probe_risk_grpo import RiskController,actor_for,attach_feedback,_reference_state
from wmsched_llm.multinode.probe_risk_replay import summary
from wmsched_llm.multinode.probe_risk_runtime import PostProbeRisk,risk_rollout
from wmsched_llm.multinode.probe_risk_train import load_inputs
from wmsched_llm.multinode.probe_risk_warmstart import (
    DEFAULTS,PROTOCOL,prepare_warmstart_batch,fit_counterfactual_warmstart)
from wmsched_llm.multinode.routing import reward
from wmsched_llm.multinode.service_quality import QualityConstraint
from wmsched_llm.multinode.session import digest


def run(args):
    began=time.perf_counter();torch.set_num_threads(4)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=False)
    artifact,data,restored,bank=load_inputs(args.root,args.initializer,args.device)
    assignments=dict(zip(map(tuple,artifact['keys']),artifact['assignment']))
    training={key for key,fold in assignments.items() if fold!=args.fold}
    view=training_view(data,training,set(assignments)-training | set(map(tuple,artifact['reserved_keys'])))
    item=next(row for row in artifact['folds'] if row['number']==args.fold)
    scorer=PostProbeRisk(bank,NumericRisk.from_state(item['head_state']),item['variant'])
    actor=actor_for(view,ACTOR_CONFIG,args.device)
    corpus=torch.load(args.corpus,weights_only=True,map_location='cpu')
    batch=prepare_warmstart_batch(corpus,training_keys=training,initializer_binding=artifact['binding'],
        predictor_sha256=restored['predictor'].checkpoint_hash,
        state_dim=actor.policy_net[0].in_features)
    protocol=dict(protocol=PROTOCOL,mode='TRAIN_only_warmstart_gate',fold=args.fold,
        config=DEFAULTS,source_corpus_sha256=file_hash(args.corpus),
        informative_events=len(batch['actions']),reserved_scored=False,development_scored=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    snapshots=fit_counterfactual_warmstart(actor,batch,DEFAULTS)
    torch.save(snapshots,out/'snapshots.pt')
    references=reference_rollout(view,view['episodes']['train'])
    constraint=QualityConstraint(_reference_state(references),training_reference='same_stream')
    reports=[];best=None;best_rank=None;baseline_rank=None;best_rows=None
    for snapshot in snapshots:
        actor.load_state_dict(snapshot['router']);actor.eval()
        controller=RiskController(actor,restored['normalizer'],sampling=False,seed=2026,epsilon=0.)
        rows=risk_rollout(view,view['episodes']['train'],restored['predictor'],scorer,item['cutoffs'],controller=controller)
        attach_feedback(rows,references)
        metrics=summary(rows);metrics['mean_reward']=float(np.mean([reward(row) for row in rows]))
        report=dict(epoch=snapshot['epoch'],loss=snapshot['loss'],weighted_accuracy=snapshot['weighted_accuracy'],
            train=metrics,quality=constraint.evaluate(rows))
        rank=constraint.rank(rows,metrics['mean_reward'])
        if snapshot['epoch']==0:
            baseline_rank=rank
        if best_rank is None or rank>best_rank:
            best,best_rank,best_rows=snapshot,rank,rows
        reports.append(report);print(json.dumps(report),flush=True)
        (out/'history.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    progress=best['epoch']>0 and best_rank>baseline_rank and best_rank[0]
    saved=dict(protocol=PROTOCOL,config=ACTOR_CONFIG,warmstart_config=DEFAULTS,fold=args.fold,
        initializer_binding=artifact['binding'],training_keys=sorted(training),
        predictor_sha256=restored['predictor'].checkpoint_hash,actions_sha256=digest(view['actions']),
        head_state=scorer.head.state(),variant=scorer.variant,cutoffs=item['cutoffs'],
        normalizer={key:getattr(restored['normalizer'],key).clone() for key in ('mean','std')},
        router=best['router'],base_router=snapshots[0]['router'],selected_warmstart_epoch=best['epoch'],
        source_corpus_sha256=file_hash(args.corpus),train_progress_gate=bool(progress),
        selected_training=next(row for row in reports if row['epoch']==best['epoch']),deployable=False)
    saved['binding']=digest(_plain(saved));torch.save(saved,out/'selected.pt')
    fresh=actor_for(view,ACTOR_CONFIG,args.device)
    loaded=torch.load(out/'selected.pt',weights_only=True,map_location='cpu')
    fresh.load_state_dict(loaded['router']);fresh.eval()
    controller=RiskController(fresh,restored['normalizer'],sampling=False,seed=2026,epsilon=0.)
    frozen=risk_rollout(view,view['episodes']['train'],restored['predictor'],scorer,item['cutoffs'],controller=controller)
    fields=('joint_action','probe_status','used_probe','probe_s','quality','latency_s')
    match=len(frozen)==len(best_rows) and all(all(a[key]==b[key] for key in fields) for a,b in zip(frozen,best_rows))
    assert match
    result=dict(protocol=PROTOCOL,mode=protocol['mode'],fold=args.fold,progress_gate=bool(progress),
        selected_epoch=best['epoch'],selected_training=saved['selected_training'],
        original_training=reports[0],frozen_decisions_match=match,reserved_scored=False,
        development_scored=False,elapsed_s=time.perf_counter()-began)
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--initializer',required=True)
    parser.add_argument('--corpus',required=True);parser.add_argument('--fold',type=int,default=0)
    parser.add_argument('--device',default='cpu');parser.add_argument('--out-dir',required=True)
    run(parser.parse_args())
