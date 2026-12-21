import copy

import numpy as np
import pytest
import torch


def test_two_phase_grpo_initialization_training_and_frozen_restore(tmp_path):
    from tests.test_multinode_routing import setup
    from wmsched_llm.multinode.probe_risk import NumericRisk
    from wmsched_llm.multinode.probe_risk_runtime import PostProbeRisk,risk_rollout
    from wmsched_llm.multinode.probe_risk_grpo import (fit_policy,restore_actor,
        RiskController)
    torch.set_num_threads(1)
    data,norm,_,_=setup()
    data=copy.deepcopy(data)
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
    restored=dict(predictor=Predictor(),normalizer=norm)
    cfg=dict(seed=7,hidden_dim=8,epochs=1,episodes_per_epoch=1,group_size=4,
        update_epochs=2,learning_rate=.001,exploration_epsilon=.1)
    cutoffs={'gsm8k':0.,'mbpp':0.}
    actor,saved,history=fit_policy(data,restored,scorer,cutoffs,cfg,tmp_path,'cpu',candidate=0)
    assert saved['initialization_matches'] is True
    assert history[0]['quality']['satisfied']
    fresh=restore_actor(saved,data,restored,scorer,cutoffs,'cpu')
    one=RiskController(actor,norm,sampling=False,seed=7,epsilon=0.)
    two=RiskController(fresh,norm,sampling=False,seed=7,epsilon=0.)
    left=risk_rollout(data,data['episodes']['train'],Predictor(),scorer,cutoffs,candidate=0,controller=one)
    right=risk_rollout(data,data['episodes']['train'],Predictor(),scorer,cutoffs,candidate=0,controller=two)
    assert [(r['joint_action'],r['probe_status'],r['latency_s']) for r in left] == [
        (r['joint_action'],r['probe_status'],r['latency_s']) for r in right]
    altered=copy.deepcopy(saved);altered['cutoffs']['gsm8k']=.1
    with pytest.raises(ValueError,match='binding'):
        restore_actor(altered,data,restored,scorer,cutoffs,'cpu')
