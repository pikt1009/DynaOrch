"""Regret-weighted same-actor initialization from bound TRAIN branch returns."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .alignment import _plain
from .session import digest


PROTOCOL='paired_risk_counterfactual_warmstart_v1'
DEFAULTS=dict(seed=2026,epochs=80,learning_rate=.001,batch_size=64,checkpoint_every=20)


def validate_warmstart(saved,data,restored,scorer,cutoffs,*,initializer_binding):
    training={key for ep in data['episodes']['train'] for key in zip(ep['datasets'],ep['request_ids'])}
    ordered=list(map(tuple,saved.get('training_keys',[])))
    if (saved.get('protocol')!=PROTOCOL or saved.get('train_progress_gate') is not True
            or not initializer_binding or saved.get('initializer_binding')!=initializer_binding
            or saved.get('binding')!=digest(_plain({key:value for key,value in saved.items() if key!='binding'}))
            or saved.get('predictor_sha256')!=restored['predictor'].checkpoint_hash
            or saved.get('actions_sha256')!=digest(data['actions'])
            or set(ordered)!=training or len(ordered)!=len(training)
            or saved.get('cutoffs')!=cutoffs or saved.get('head_state')!=scorer.head.state()
            or any(key not in saved.get('normalizer',{})
                or not torch.equal(saved['normalizer'][key],getattr(restored['normalizer'],key).cpu())
                for key in ('mean','std'))):
        raise ValueError('Counterfactual warmstart binding/TRAIN qualification mismatch')
    return saved['router']


def prepare_warmstart_batch(corpus,*,training_keys,initializer_binding,predictor_sha256,state_dim):
    ordered=list(map(tuple,corpus['training_keys']))
    if (corpus.get('training_only') is not True or set(ordered)!=set(training_keys)
            or len(ordered)!=len(set(ordered))
            or corpus.get('initializer_binding')!=initializer_binding
            or corpus.get('predictor_sha256')!=predictor_sha256):
        raise ValueError('Counterfactual teacher must be bound to the exact TRAIN partition and inputs')
    states,returns=corpus['states'],corpus['returns']
    if (states.ndim!=2 or states.shape[1]!=state_dim or returns.shape!=(len(states),2)
            or not torch.isfinite(states).all() or not torch.isfinite(returns).all()):
        raise ValueError('Aligned finite counterfactual teacher features and returns required')
    gap=returns[:,1]-returns[:,0];chosen=gap.abs()>1e-8
    if not chosen.any():
        raise ValueError('No informative TRAIN branch choices; keep the original initializer')
    weight=gap[chosen].abs().float();weight=weight/weight.mean()
    return dict(states=states[chosen].float(),actions=returns[chosen].argmax(-1),
        action_masks=torch.ones(int(chosen.sum()),2),
        logit_bias=torch.tensor([0.,1.]).expand(int(chosen.sum()),2).clone(),
        sample_weights=weight)


def fit_counterfactual_warmstart(actor,batch,config):
    config=dict(DEFAULTS,**config)
    for name in ('epochs','batch_size','checkpoint_every'):
        if type(config[name]) is not int or config[name]<1:
            raise ValueError('Positive fixed warmstart budget required')
    if (config['epochs']%config['checkpoint_every'] or not math.isfinite(config['learning_rate'])
            or config['learning_rate']<=0):
        raise ValueError('Invalid fixed warmstart checkpoint/learning-rate budget')
    device=next(actor.parameters()).device
    batch={key:value.to(device) for key,value in batch.items()}
    n=len(batch['actions']);weights=batch['sample_weights']
    if (not n or weights.shape!=(n,) or not torch.isfinite(weights).all() or (weights<=0).any()):
        raise ValueError('Positive finite TRAIN regret weights required')
    weights=weights/weights.mean()
    generator=torch.Generator().manual_seed(config['seed'])
    optimizer=torch.optim.Adam(actor.policy_net.parameters(),lr=config['learning_rate'])
    def snapshot(epoch):
        actor.eval()
        with torch.no_grad():
            logits=actor(batch['states'],batch['action_masks'],logit_bias=batch['logit_bias'])
            losses=F.cross_entropy(logits,batch['actions'],reduction='none')
            loss=float((losses*weights).mean())
            accuracy=float((logits.argmax(-1).eq(batch['actions'])*weights).sum()/weights.sum())
        return dict(epoch=epoch,loss=loss,weighted_accuracy=accuracy,
            router={key:value.detach().cpu().clone() for key,value in actor.state_dict().items()})
    snapshots=[snapshot(0)]
    for epoch in range(1,config['epochs']+1):
        actor.train()
        for ids in torch.randperm(n,generator=generator).split(config['batch_size']):
            ids=ids.to(device);optimizer.zero_grad(set_to_none=True)
            logits=actor(batch['states'][ids],batch['action_masks'][ids],logit_bias=batch['logit_bias'][ids])
            loss=(F.cross_entropy(logits,batch['actions'][ids],reduction='none')*weights[ids]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite counterfactual warmstart loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(actor.policy_net.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        if epoch%config['checkpoint_every']==0:
            snapshots.append(snapshot(epoch))
    return snapshots
