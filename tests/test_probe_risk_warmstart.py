import copy

import numpy as np
import pytest
import torch


def corpus():
    return dict(training_only=True,training_keys=[('gsm8k','a'),('mbpp','b')],
        initializer_binding='initial',predictor_sha256='predictor',
        states=torch.tensor([[-1.,0.],[1.,0.],[0.,0.]]),
        returns=torch.tensor([[1.,0.],[0.,2.],[1.,1.]]))


def prepare(value):
    from wmsched_llm.multinode.probe_risk_warmstart import prepare_warmstart_batch
    return prepare_warmstart_batch(value,training_keys={('gsm8k','a'),('mbpp','b')},
        initializer_binding='initial',predictor_sha256='predictor',state_dim=2)


def test_branch_teacher_is_train_bound_and_ignores_return_ties():
    batch=prepare(corpus())
    assert batch['actions'].tolist()==[0,1]
    assert batch['sample_weights'].tolist()==pytest.approx([2/3,4/3])
    assert batch['states'].shape==(2,2)
    for field,value in [('training_only',False),('initializer_binding','changed'),
            ('predictor_sha256','changed'),('training_keys',[('gsm8k','validation')])]:
        changed=corpus();changed[field]=value
        with pytest.raises(ValueError,match='bound'):
            prepare(changed)


def test_teacher_rejects_nonfinite_features_and_no_informative_choices():
    changed=corpus();changed['states'][0,0]=float('nan')
    with pytest.raises(ValueError,match='finite'):
        prepare(changed)
    changed=corpus();changed['returns'][:]=1.
    with pytest.raises(ValueError,match='informative'):
        prepare(changed)


def test_same_actor_warmstart_learns_a_weighted_preference_and_keeps_epoch_zero():
    from wmsched_llm.multinode.probe_risk_warmstart import fit_counterfactual_warmstart
    from wmsched_llm.routing.grpo import GRPORouter
    torch.set_num_threads(1);torch.manual_seed(7)
    actor=GRPORouter(2,2,hidden_dim=8,residual_scale=2.)
    torch.nn.init.zeros_(actor.policy_net[-1].weight);torch.nn.init.zeros_(actor.policy_net[-1].bias)
    actor.reference_net.load_state_dict(actor.policy_net.state_dict())
    original=copy.deepcopy(actor.state_dict())
    batch=dict(states=torch.zeros(2,2),actions=torch.tensor([0,1]),
        action_masks=torch.ones(2,2),logit_bias=torch.tensor([[0.,1.],[0.,1.]]),
        sample_weights=torch.tensor([10.,1.]))
    snapshots=fit_counterfactual_warmstart(actor,batch,dict(seed=7,epochs=60,
        learning_rate=.01,batch_size=2,checkpoint_every=20))
    assert [row['epoch'] for row in snapshots]==[0,20,40,60]
    assert all(torch.equal(snapshots[0]['router'][key],value) for key,value in original.items())
    assert snapshots[-1]['loss']<snapshots[0]['loss']
    with torch.no_grad():
        logits=actor(batch['states'],batch['action_masks'],logit_bias=batch['logit_bias'])
    assert logits.argmax(-1).tolist()==[0,0]


def warm_case():
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk import NumericRisk
    from wmsched_llm.multinode.probe_risk_grpo import checkpoint_binding
    from wmsched_llm.multinode.session import digest
    data,norm,predictor,scorer,cfg,actor,_,_=case()
    scorer.head=NumericRisk.fit(np.zeros((len(scorer.bank['keys']),2)),np.zeros(len(scorer.bank['keys']),dtype=int))
    for ep in data['episodes']['train']:
        ep['arrivals']=torch.arange(len(ep['context'])+1,dtype=torch.float32)*100+100
    with torch.no_grad():
        actor.policy_net[-1].bias.copy_(torch.tensor([1.,-1.]))
    cutoffs={'gsm8k':0.,'mbpp':0.}
    saved=dict(protocol='paired_risk_counterfactual_warmstart_v1',train_progress_gate=True,
        config=cfg,initializer_binding='initial',predictor_sha256=predictor.checkpoint_hash,
        actions_sha256=digest(data['actions']),head_state=scorer.head.state(),cutoffs=cutoffs,
        training_keys=sorted(scorer.bank['keys']),normalizer={k:getattr(norm,k).clone() for k in ('mean','std')},
        router=copy.deepcopy(actor.state_dict()),selected_warmstart_epoch=80,source_corpus_sha256='corpus')
    saved['binding']=checkpoint_binding(saved)
    return data,dict(normalizer=norm,predictor=predictor),scorer,cfg,cutoffs,saved


def test_grpo_warmstart_validation_rejects_changed_binding_or_wrong_train_partition():
    from wmsched_llm.multinode.probe_risk_warmstart import validate_warmstart
    from wmsched_llm.multinode.probe_risk_grpo import checkpoint_binding
    data,restored,scorer,_,cutoffs,saved=warm_case()
    validate_warmstart(saved,data,restored,scorer,cutoffs,initializer_binding='initial')
    for field,value in [('train_progress_gate',False),('initializer_binding','changed'),
            ('training_keys',[('gsm8k','unknown')]),('source_corpus_sha256','changed')]:
        changed=copy.deepcopy(saved);changed[field]=value
        if field!='source_corpus_sha256':
            changed['binding']=checkpoint_binding(changed)
        with pytest.raises(ValueError,match='warmstart'):
            validate_warmstart(changed,data,restored,scorer,cutoffs,initializer_binding='initial')


def test_grpo_initializes_from_quality_qualified_warmstart_without_claiming_grpo_gain(tmp_path):
    from wmsched_llm.multinode.probe_risk_grpo import fit_policy,restore_actor
    data,restored,scorer,cfg,cutoffs,saved=warm_case()
    _,checkpoint,history=fit_policy(data,restored,scorer,cutoffs,cfg,tmp_path,'cpu',candidate=0,
        metadata=dict(initializer_binding='initial'),warmstart=saved)
    assert checkpoint['initialization_kind']=='counterfactual_warmstart'
    assert checkpoint['counterfactual_warmstart']['source_binding']==saved['binding']
    assert checkpoint['selected_stage']=='counterfactual_warmstart'
    assert history[0]['stage']=='counterfactual_warmstart'
    assert history[0]['train']['mean_reward']>history[0]['risk_initializer_train']['mean_reward']
    restore_actor(checkpoint,data,restored,scorer,cutoffs,'cpu')
