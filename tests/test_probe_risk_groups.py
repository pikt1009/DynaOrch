import copy
import os
import subprocess
import sys

import numpy as np
import pytest
import torch


def case():
    from tests.test_multinode_routing import setup
    from wmsched_llm.multinode.alignment import reference_rollout
    from wmsched_llm.multinode.probe_risk import NumericRisk
    from wmsched_llm.multinode.probe_risk_runtime import PostProbeRisk
    from wmsched_llm.multinode.probe_risk_grpo import actor_for,_reference_state
    from wmsched_llm.multinode.service_quality import QualityConstraint

    torch.set_num_threads(1)
    data,norm,_,_=setup();data=copy.deepcopy(data)
    data['quality_baseline']={'gsm8k':[.5,.9,0.],'mbpp':[.5,.9,0.]}
    data['catalog']['max_probe_fraction']=1.
    for ep in data['episodes']['train']:
        ep['quality'][:]=1.;ep['context'][:,9]=100.
        ep['private_requests']=[False]*len(ep['context']);ep['probe_latency_s'][:]=.5
    keys=sorted({key for ep in data['episodes']['train'] for key in zip(ep['datasets'],ep['request_ids'])})
    head=NumericRisk.fit(np.zeros((len(keys),2)),np.full(len(keys),2))
    scorer=PostProbeRisk(dict(keys=keys,raw=np.zeros((len(keys),2))),head,'raw')
    class Predictor:
        checkpoint_hash='fixture'
        def fork(self):
            return self
        def predict(self,session):
            return dict(latency_s=torch.tensor([1.,10.,0.]),quality_prob=torch.tensor([.5,.9,0.]),
                constraint_prob=torch.tensor([.1,.1,1.]))
        def commit(self,action,feedback):
            pass
    cfg=dict(seed=7,hidden_dim=8,epochs=1,group_size=8,update_epochs=2,
        learning_rate=.001,exploration_epsilon=.2,grouping='shared_prefix',decision_groups_per_epoch=2)
    references=reference_rollout(data,data['episodes']['train'])
    by_episode={i:[r for r in references if r['episode']==i] for i in range(len(data['episodes']['train']))}
    constraint=QualityConstraint(_reference_state(references),training_reference='same_stream')
    return data,norm,Predictor(),scorer,cfg,actor_for(data,cfg,'cpu'),by_episode,constraint


def collect(fixture,events):
    from wmsched_llm.multinode.probe_risk_groups import collect_shared_prefix_groups
    data,norm,predictor,scorer,cfg,actor,references,constraint=fixture
    return collect_shared_prefix_groups(actor,data,predictor,scorer,{'gsm8k':0.,'mbpp':0.},
        norm,events,references,constraint,cfg,seed=2026,candidate=0)


def test_groups_share_exact_target_state_and_actual_sampling_log_probability():
    fixture=case();events=[dict(episode=0,step=0,phase=0),dict(episode=0,step=0,phase=1)]
    feedback,batch,audit=collect(fixture,events)
    assert len(feedback)>0 and len(batch['actions'])==16
    assert audit['shared_prefix_verified'] and audit['groups']==2
    actor,cfg=fixture[5],fixture[4]
    for gid in batch['group_ids'].unique():
        states=batch['states'][batch['group_ids']==gid]
        assert torch.equal(states,states[:1].expand_as(states))
    with torch.no_grad():
        logits=actor(batch['states'],batch['action_masks'],logit_bias=batch['logit_bias'],
            exploration_epsilon=cfg['exploration_epsilon'])
    expected=logits.log_softmax(-1).gather(1,batch['actions'][:,None]).flatten()
    assert torch.equal(expected,batch['old_log_probs'])
    assert len(batch['actions'].unique())==2


def test_future_train_answers_change_returns_not_target_policy_inputs_or_actions():
    fixture=case();events=[dict(episode=0,step=0,phase=0)]
    _,before,_=collect(fixture,events)
    changed=list(fixture);changed[0]=copy.deepcopy(changed[0])
    changed[0]['episodes']['train'][0]['quality'][-1]=0.
    from wmsched_llm.multinode.alignment import reference_rollout
    anchors=reference_rollout(changed[0],changed[0]['episodes']['train'])
    changed[6]={i:[r for r in anchors if r['episode']==i] for i in range(len(changed[0]['episodes']['train']))}
    _,after,_=collect(changed,events)
    for field in ('states','actions','action_masks','old_log_probs','logit_bias'):
        assert torch.equal(before[field],after[field])
    assert not torch.equal(before['rewards'],after['rewards'])


def test_unreachable_or_outside_train_event_is_rejected():
    for event in (dict(episode=0,step=999,phase=0),dict(episode=999,step=0,phase=0)):
        with pytest.raises(ValueError,match='event'):
            collect(case(),[event])


def test_optional_grouping_has_real_update_and_bound_frozen_restore(tmp_path):
    from wmsched_llm.multinode.probe_risk_grpo import fit_policy,restore_actor
    data,norm,predictor,scorer,cfg,_,_,_=case()
    restored=dict(predictor=predictor,normalizer=norm);cutoffs={'gsm8k':0.,'mbpp':0.}
    _,saved,history=fit_policy(data,restored,scorer,cutoffs,cfg,tmp_path,'cpu',candidate=0)
    assert saved['initialization_matches'] and saved['optimizer_steps']==2
    assert history[1]['grouping_diagnostics']['shared_prefix_verified']
    assert history[1]['grouping_diagnostics']['groups']==2
    assert saved['config']['grouping']=='shared_prefix'
    restore_actor(saved,data,restored,scorer,cutoffs,'cpu')


def test_cli_exposes_grouping_without_changing_legacy_default():
    result=subprocess.run([sys.executable,'-B','-m','wmsched_llm.multinode.probe_risk_train','--help'],
        env=dict(os.environ),capture_output=True,text=True,check=False)
    assert result.returncode==0
    assert '--grouping {trajectory_position,shared_prefix}' in result.stdout
