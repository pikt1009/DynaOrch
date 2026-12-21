"""TRAIN-only two-phase GRPO over the frozen, costed paired-risk initializer."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .alignment import _plain, reference_rollout
from .probe_risk_replay import summary
from .probe_risk_runtime import risk_rollout
from .routing import policy_features, reward, training_returns
from .service_quality import QualityConstraint
from .session import digest
from ..routing.grpo import GRPORouter


PROTOCOL='two_phase_paired_risk_grpo_v1'
DEFAULTS=dict(seed=2026,hidden_dim=64,epochs=8,episodes_per_epoch=4,group_size=4,
    update_epochs=4,learning_rate=.0003,exploration_epsilon=.1)


def actor_for(data,config,device):
    torch.manual_seed(config['seed'])
    actor=GRPORouter(len(data['state_names'])+3*len(data['actions'])+3,2,
        hidden_dim=config['hidden_dim'],clip_ratio=.2,kl_coef=.01,residual_scale=2.).to(device)
    torch.nn.init.zeros_(actor.policy_net[-1].weight)
    torch.nn.init.zeros_(actor.policy_net[-1].bias)
    actor.reference_net.load_state_dict(actor.policy_net.state_dict())
    return actor


class RiskController:
    def __init__(self,actor,normalizer,*,sampling,seed,epsilon):
        self.actor,self.normalizer,self.sampling,self.epsilon=actor,normalizer,sampling,epsilon
        self.device=next(actor.parameters()).device
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.entries=[]

    def choose(self,session,forecast,*,phase,score,cutoff,episode,step):
        if phase not in (0,1) or (phase==0 and score!=0.):
            raise ValueError('Pre-probe policy cannot consume a post-probe score')
        if phase==1 and session.env.cursor not in session.env.probed:
            raise RuntimeError('Post-probe policy requires successful probing')
        feature=policy_features(session.state(),forecast,self.normalizer,method='rssm')
        feature=torch.cat((feature,feature.new_tensor([[phase,score,cutoff]])),-1).to(self.device)
        if not torch.isfinite(feature).all():
            raise ValueError('Nonfinite two-phase policy features')
        mask=feature.new_ones((1,2));bias=feature.new_tensor([[0.,1.]])
        self.actor.eval()
        with torch.no_grad():
            logits=self.actor(feature,mask,logit_bias=bias,
                exploration_epsilon=self.epsilon if self.sampling else 0.)
            selected=(torch.multinomial(logits.softmax(-1),1,generator=self.generator).flatten()
                if self.sampling else logits.argmax(-1))
            old=logits.log_softmax(-1).gather(1,selected[:,None]).flatten()
        self.entries.append(dict(states=feature.detach(),actions=selected.detach(),
            action_masks=mask,old_log_probs=old,logit_bias=bias,
            episode=episode,step=step,phase=phase))
        return bool(selected.item())


def attach_feedback(rows,references):
    if len(rows)!=len(references):
        raise ValueError('Paired TRAIN reference length mismatch')
    for row,anchor in zip(rows,references):
        if any(row[key]!=anchor[key] for key in ('dataset','request_id','step')):
            raise ValueError('Paired TRAIN reference identities mismatch')
        row.update(reference_quality=anchor['quality'],reference_action=anchor['reference_action'])


def _reference_state(rows):
    counts={task:sum(row['dataset']==task for row in rows) for task in {r['dataset'] for r in rows}}
    return dict(targets={task:sum(r['quality'] for r in rows if r['dataset']==task)/n
        for task,n in counts.items()},frequencies={task:n/len(rows) for task,n in counts.items()})


def checkpoint_binding(saved):
    return digest(_plain({key:value for key,value in saved.items() if key!='binding'}))


def restore_actor(saved,data,restored,scorer,cutoffs,device):
    if (saved.get('protocol')!=PROTOCOL or saved.get('binding')!=checkpoint_binding(saved)
            or saved['cutoffs']!=cutoffs or saved['head_state']!=scorer.head.state()
            or saved['predictor_sha256']!=restored['predictor'].checkpoint_hash
            or saved['actions_sha256']!=digest(data['actions'])
            or any(not torch.equal(saved['normalizer'][key],getattr(restored['normalizer'],key).cpu())
                for key in ('mean','std'))):
        raise ValueError('Frozen paired-risk actor binding mismatch')
    actor=actor_for(data,saved['config'],device)
    actor.load_state_dict(saved['router']);actor.eval()
    return actor


def fit_policy(data,restored,scorer,cutoffs,config,output,device,*,candidate=2,metadata=None,warmstart=None,
        epoch_observer=None):
    config=dict(DEFAULTS,**config);output=Path(output)
    for name in ('seed','hidden_dim','epochs','episodes_per_epoch','group_size','update_epochs'):
        if type(config[name]) is not int or config[name]<int(name!='epochs'):
            raise ValueError('Invalid fixed GRPO integer budget')
    if (config['group_size']<2 or not 0<=config['exploration_epsilon']<1
            or not math.isfinite(config['learning_rate']) or config['learning_rate']<=0):
        raise ValueError('Invalid fixed GRPO sampling/update budget')
    grouping=config.get('grouping','trajectory_position')
    if grouping not in ('trajectory_position','shared_prefix'):
        raise ValueError('Unknown GRPO grouping protocol')
    event_budget=config.get('decision_groups_per_epoch',4)
    if type(event_budget) is not int or event_budget<1:
        raise ValueError('Invalid shared-prefix decision budget')
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU substitution')
    warmstart_router=None
    if warmstart is not None:
        from .probe_risk_warmstart import validate_warmstart
        warmstart_router=validate_warmstart(warmstart,data,restored,scorer,cutoffs,
            initializer_binding=(metadata or {}).get('initializer_binding'))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'best.pt').exists() or (output/'history.json').exists():
        raise FileExistsError('Use a new paired-risk GRPO output directory')
    episodes=data['episodes']['train'];normalizer=restored['normalizer'];predictor=restored['predictor']
    reference=reference_rollout(data,episodes)
    reference_by_episode={index:[r for r in reference if r['episode']==index] for index in range(len(episodes))}
    constraint=QualityConstraint(_reference_state(reference),training_reference='same_stream')
    actor=actor_for(data,config,device);initial=copy.deepcopy(actor.state_dict())
    baseline=risk_rollout(data,episodes,predictor,scorer,cutoffs,candidate=candidate)
    decision_events=[]
    def measure():
        nonlocal decision_events
        controller=RiskController(actor,normalizer,sampling=False,seed=config['seed'],epsilon=0.)
        rows=risk_rollout(data,episodes,predictor,scorer,cutoffs,candidate=candidate,controller=controller)
        decision_events=[{key:entry[key] for key in ('episode','step','phase')} for entry in controller.entries]
        attach_feedback(rows,reference)
        return rows
    rows=measure()
    deterministic_fields=('joint_action','probe_status','used_probe','probe_s','quality','latency_s')
    initialization_matches=len(rows)==len(baseline) and all(
        all(a[key]==b[key] for key in deterministic_fields) for a,b in zip(rows,baseline))
    if not initialization_matches:
        raise ValueError('Zero residual does not reproduce frozen risk initializer')
    if not constraint.evaluate(rows)['satisfied']:
        raise ValueError('Frozen initializer failed TRAIN quality gate')
    metrics=summary(rows);metrics['mean_reward']=float(np.mean([reward(r) for r in rows]))
    history=[dict(epoch=0,train=metrics,quality=constraint.evaluate(rows),optimizer_steps=0)]
    risk_initialization=copy.deepcopy(initial)
    if warmstart_router is not None:
        risk_metrics=metrics;risk_quality=history[0]['quality']
        risk_rank=constraint.rank(rows,metrics['mean_reward'])
        actor.load_state_dict(warmstart_router)
        actor.reference_net.load_state_dict(actor.policy_net.state_dict())
        actor.reference_net.requires_grad_(False)
        initial=copy.deepcopy(actor.state_dict());rows=measure()
        metrics=summary(rows);metrics['mean_reward']=float(np.mean([reward(r) for r in rows]))
        if not constraint.evaluate(rows)['satisfied'] or constraint.rank(rows,metrics['mean_reward'])<=risk_rank:
            raise ValueError('Counterfactual warmstart must improve full TRAIN reward under the quality floor')
        history=[dict(epoch=0,stage='counterfactual_warmstart',train=metrics,
            quality=constraint.evaluate(rows),optimizer_steps=0,
            risk_initializer_train=risk_metrics,risk_initializer_quality=risk_quality)]
    best,best_epoch,best_rank=copy.deepcopy(initial),0,constraint.rank(rows,metrics['mean_reward'])
    def observe_epoch(epoch, records):
        if epoch_observer is not None:
            epoch_observer(dict(epoch=epoch, rows=copy.deepcopy(records),
                router={key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}))
    observe_epoch(0, rows)
    optimizer=torch.optim.Adam(actor.policy_net.parameters(),lr=config['learning_rate'])
    rng=np.random.default_rng(config['seed']);total_steps=0
    began=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        epoch_began=time.perf_counter();batches=[];feedback=[];grouping_diagnostics=None;batch=None
        if grouping=='shared_prefix' and decision_events:
            from .probe_risk_groups import collect_shared_prefix_groups
            selected=rng.choice(len(decision_events),min(event_budget,len(decision_events)),replace=False)
            events=[decision_events[int(index)] for index in selected]
            feedback,batch,grouping_diagnostics=collect_shared_prefix_groups(actor,data,predictor,scorer,
                cutoffs,normalizer,events,reference_by_episode,constraint,config,
                seed=config['seed']+epoch*1000000,candidate=candidate)
        indices=(rng.choice(len(episodes),min(config['episodes_per_epoch'],len(episodes)),replace=False)
            if grouping=='trajectory_position' else [])
        for group,index in enumerate(indices):
            for sample in range(config['group_size']):
                controller=RiskController(actor,normalizer,sampling=True,
                    seed=config['seed']+epoch*1000000+group*1000+sample,epsilon=config['exploration_epsilon'])
                rows=risk_rollout(data,[episodes[int(index)]],predictor,scorer,cutoffs,
                    candidate=candidate,controller=controller)
                attach_feedback(rows,reference_by_episode[int(index)])
                feedback.extend(rows)
                returns=training_returns(rows,credit='return_to_go',quality_constraint=constraint)
                for entry in controller.entries:
                    item={key:entry[key] for key in ('states','actions','action_masks','old_log_probs','logit_bias')}
                    item['rewards']=entry['states'].new_tensor([returns[entry['step']]])
                    item['group_ids']=torch.tensor([group*100000+entry['step']*2+entry['phase']],
                        dtype=torch.long,device=entry['states'].device)
                    batches.append(item)
        losses=[]
        if batches:
            batch={key:torch.cat([item[key] for item in batches]) for key in batches[0]}
        if batch is not None:
            actor.train()
            for _ in range(config['update_epochs']):
                optimizer.zero_grad(set_to_none=True)
                loss=actor.compute_loss(**batch,exploration_epsilon=config['exploration_epsilon'])['total_loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite paired-risk GRPO loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(actor.policy_net.parameters(),5.,error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach()));total_steps+=1
        constraint.update(feedback)
        rows=measure();metrics=summary(rows);metrics['mean_reward']=float(np.mean([reward(r) for r in rows]))
        rank=constraint.rank(rows,metrics['mean_reward'])
        observe_epoch(epoch, rows)
        if rank>best_rank:
            best,best_epoch,best_rank=copy.deepcopy(actor.state_dict()),epoch,rank
        report=dict(epoch=epoch,train=metrics,quality=constraint.evaluate(rows),
            optimizer_steps=len(losses),mean_loss=float(np.mean(losses)) if losses else None,
            elapsed_s=time.perf_counter()-epoch_began)
        if grouping=='shared_prefix':
            report['grouping_diagnostics']=grouping_diagnostics or dict(groups=0,
                shared_prefix_verified=True,sampled_decisions=0,reason='no reachable TRAIN decisions')
        history.append(report)
        (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(f"paired-risk GRPO epoch={epoch} TRAIN joint={metrics['joint']:.4f} "
            f"quality_pass={report['quality']['satisfied']} probes={metrics['probes']} "
            f"seconds={report['elapsed_s']:.1f}",flush=True)
    actor.load_state_dict(best);actor.eval()
    saved=dict(protocol=PROTOCOL,config=config,cutoffs=cutoffs,head_state=scorer.head.state(),
        variant=scorer.variant,predictor_sha256=predictor.checkpoint_hash,actions_sha256=digest(data['actions']),
        training_keys=sorted({key for ep in episodes for key in zip(ep['datasets'],ep['request_ids'])}),
        router={k:v.detach().cpu().clone() for k,v in best.items()},
        initialization={k:v.detach().cpu().clone() for k,v in initial.items()},
        normalizer={key:getattr(normalizer,key).detach().cpu().clone() for key in ('mean','std')},
        initialization_matches=initialization_matches,best_epoch=best_epoch,
        best_training_quality=history[best_epoch]['quality'],optimizer_steps=total_steps,
        training_elapsed_s=time.perf_counter()-began,metadata=metadata or {},deployable=False)
    if warmstart is not None:
        saved.update(initialization_kind='counterfactual_warmstart',
            selected_stage='counterfactual_warmstart' if best_epoch==0 else 'grpo',
            risk_initialization={key:value.detach().cpu().clone() for key,value in risk_initialization.items()},
            counterfactual_warmstart=dict(source_binding=warmstart['binding'],
                source_corpus_sha256=warmstart['source_corpus_sha256'],
                selected_epoch=warmstart['selected_warmstart_epoch']))
    saved['binding']=checkpoint_binding(saved);torch.save(saved,output/'best.pt')
    return actor,saved,history
