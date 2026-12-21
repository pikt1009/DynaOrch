"""State-aligned, single-decision perturbations with greedy continuation."""
from __future__ import annotations

import torch

from .probe_risk_grpo import RiskController,attach_feedback
from .probe_risk_runtime import risk_rollout
from .routing import training_returns


class SharedPrefixController(RiskController):
    def __init__(self,actor,normalizer,*,target,seed,epsilon):
        super().__init__(actor,normalizer,sampling=False,seed=seed,epsilon=epsilon)
        self.target,self.target_entry=target,None

    def choose(self,session,forecast,**kwargs):
        target=(kwargs['step'],kwargs['phase'])==self.target
        if target and self.target_entry is not None:
            raise ValueError('TRAIN event was reached twice')
        self.sampling=target
        try:
            choice=super().choose(session,forecast,**kwargs)
        finally:
            self.sampling=False
        if target:
            self.target_entry=self.entries[-1]
        return choice


def collect_shared_prefix_groups(actor,data,predictor,scorer,cutoffs,normalizer,
        events,references,constraint,config,*,seed,candidate=2):
    if not events or config['group_size']<2:
        raise ValueError('Shared-prefix TRAIN events and at least two samples required')
    episodes=data['episodes']['train'];batches=[];feedback=[]
    audit=dict(groups=len(events),shared_prefix_verified=True,varying_reward_groups=0,
        varying_action_groups=0,sampled_decisions=0)
    for group,event in enumerate(events):
        if (any(type(event.get(key)) is not int for key in ('episode','step','phase'))
                or not 0<=event['episode']<len(episodes)
                or not 0<=event['step']<len(episodes[event['episode']]['context'])
                or event['phase'] not in (0,1)):
            raise ValueError('Unknown TRAIN event')
        episode=episodes[event['episode']];expected=None;rewards=[];actions=[]
        for sample in range(config['group_size']):
            controller=SharedPrefixController(actor,normalizer,
                target=(event['step'],event['phase']),seed=seed+group*1000+sample,
                epsilon=config['exploration_epsilon'])
            rows=risk_rollout(data,[episode],predictor,scorer,cutoffs,
                candidate=candidate,controller=controller)
            entry=controller.target_entry
            if entry is None:
                raise ValueError('Unreachable TRAIN event under the current greedy prefix')
            if expected is None:
                expected={key:entry[key].clone() for key in ('states','action_masks','logit_bias')}
            if any(not torch.equal(entry[key],value) for key,value in expected.items()):
                raise ValueError('Shared-prefix TRAIN event has inconsistent policy inputs')
            attach_feedback(rows,references[event['episode']]);feedback.extend(rows)
            value=training_returns(rows,credit='return_to_go',quality_constraint=constraint)[event['step']]
            item={key:entry[key] for key in ('states','actions','action_masks','old_log_probs','logit_bias')}
            item.update(rewards=entry['states'].new_tensor([value]),
                group_ids=torch.tensor([group],dtype=torch.long,device=entry['states'].device))
            batches.append(item);rewards.append(value);actions.append(int(entry['actions'].item()))
        audit['varying_reward_groups']+=int(max(rewards)-min(rewards)>1e-9)
        audit['varying_action_groups']+=int(len(set(actions))>1)
    batch={key:torch.cat([item[key] for item in batches]) for key in batches[0]}
    audit['sampled_decisions']=len(batch['actions'])
    return feedback,batch,audit
