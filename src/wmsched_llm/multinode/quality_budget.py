"""Causal per-task predicted-quality credits, not a true-quality certificate."""
from __future__ import annotations

import math
import torch


PROTOCOL='causal_per_task_predicted_quality_credit_v1'


def configured_fraction(config):
    value=config.get('quality_budget_fraction',1.)
    if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('quality_budget_fraction must be a finite probability')
    return float(value)


class PredictedQualityBudget:
    def __init__(self,tasks,*,fraction):
        self.tasks=sorted(tasks)
        if (not self.tasks or len(set(self.tasks))!=len(self.tasks)
                or any(not isinstance(t,str) or not t for t in self.tasks)):
            raise ValueError('Explicit distinct task budgets required')
        self.fraction=configured_fraction({'quality_budget_fraction':fraction})
        self.balances={t:0. for t in self.tasks}
        self.counts={t:0 for t in self.tasks}
        self.pending=None
        self.last_token=-1

    def prepare(self,task,token,quality,allowed,reference,*,delta_lower=None):
        q=torch.as_tensor(quality).detach().double().cpu().clone()
        allowed=torch.as_tensor(allowed).detach().cpu().clone()
        if (task not in self.balances or type(token) is not int or token<0
                or q.ndim!=1 or allowed.shape!=q.shape or allowed.dtype!=torch.bool
                or not torch.isfinite(q).all() or ((q<0)|(q>1)).any()
                or type(reference) is not int or not 0<=reference<len(q) or not allowed[reference]):
            raise ValueError('Invalid predicted budget query')
        if token<=self.last_token:
            raise RuntimeError('Stale or duplicate budget decision')
        point_delta=q-q[reference]
        delta=point_delta if delta_lower is None else torch.as_tensor(delta_lower).detach().double().cpu().clone()
        if (delta.shape!=q.shape or not torch.isfinite(delta).all()
                or ((delta < -1)|(delta > 1)).any() or abs(float(delta[reference]))>1e-12
                or (delta>point_delta+1e-12).any()):
            raise ValueError('Invalid conservative quality delta bounds')
        mode='point_prediction' if delta_lower is None else 'train_oof_supported_delta'
        if self.pending is not None:
            old=self.pending
            if (task!=old['task'] or token!=old['token'] or reference!=old['reference']
                    or not torch.equal(q,old['q']) or not torch.equal(allowed,old['allowed'])
                    or not torch.equal(delta,old['delta']) or mode!=old['mode']):
                raise RuntimeError('Uncommitted budget query changed')
            return old['mask'].clone()
        mask=allowed & (delta>=-self.fraction*self.balances[task]-1e-12)
        if delta_lower is not None:
            mask &= delta>-1.+1e-12
        self.pending=dict(task=task,token=token,q=q,allowed=allowed,reference=reference,
                          delta=delta,mask=mask,mode=mode,point_delta=point_delta)
        return mask.clone()

    def commit(self,task,token,action):
        p=self.pending
        if p is None or p['task']!=task or p['token']!=token:
            raise RuntimeError('No matching pending budget decision')
        if type(action) is not int or not 0<=action<len(p['mask']) or not p['mask'][action]:
            raise ValueError('Selected action is masked by the predicted quality budget')
        before=self.balances[task];delta=float(p['delta'][action]);after=before+delta
        if after < -1e-9:
            raise RuntimeError('Predicted quality budget overspend')
        self.balances[task]=max(after,0.)
        self.counts[task]+=1
        self.last_token=token
        self.pending=None
        return dict(quality_budget_before=before,quality_budget_after=self.balances[task],
            quality_budget_delta=delta,quality_budget_task_count=self.counts[task],
            quality_budget_fraction=self.fraction,quality_budget_credit_mode=p['mode'],
            quality_budget_point_delta=float(p['point_delta'][action]))

    def features(self):
        return torch.tensor([value for task in self.tasks
            for value in (math.log1p(self.balances[task]),math.log1p(self.counts[task]))]).clamp(0.,10.)


def enabled(config):
    return config.get('quality_guard',False) and config.get('quality_guard_scope')=='predicted_budget'


def feature_width(config,data):
    return 2*len(data['quality_baseline']) if enabled(config) else 0


def commit(session,action):
    ledger=getattr(session,'_predicted_quality_budget',None)
    if ledger is None:
        return {}
    task=session.env.episode['datasets'][session.env.cursor]
    return ledger.commit(task,session.env.cursor,action)
