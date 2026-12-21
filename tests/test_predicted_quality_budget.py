import copy

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_quality_margin_calibration import configure


def test_ledger_earns_then_spends_only_its_own_task_credit():
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget
    ledger=PredictedQualityBudget(['gsm8k','mbpp'],fraction=.5)
    allowed=torch.tensor([True,True,False])
    mask=ledger.prepare('gsm8k',0,torch.tensor([.99,.9,0.]),allowed,1)
    assert mask.tolist()==[True,True,False]
    audit=ledger.commit('gsm8k',0,0)
    assert audit['quality_budget_after']==pytest.approx(.09)
    mask=ledger.prepare('mbpp',1,torch.tensor([.87,.9,0.]),allowed,1)
    assert not mask[0]
    ledger.commit('mbpp',1,1)
    mask=ledger.prepare('gsm8k',2,torch.tensor([.87,.9,0.]),allowed,1)
    assert mask[0]
    audit=ledger.commit('gsm8k',2,0)
    assert audit['quality_budget_after']==pytest.approx(.06,abs=1e-7)
    assert ledger.features().shape==(4,)
    assert ledger.balances['mbpp']==0.


def test_ledger_rejects_overspend_duplicates_and_does_not_share_trajectories():
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget
    ledger=PredictedQualityBudget(['gsm8k'],fraction=1.)
    q=torch.tensor([.7,.9,0.]);allowed=torch.tensor([True,True,False])
    mask=ledger.prepare('gsm8k',0,q,allowed,1)
    assert mask.tolist()==[False,True,False]
    with pytest.raises(ValueError,match='masked|budget'):
        ledger.commit('gsm8k',0,0)
    ledger.commit('gsm8k',0,1)
    with pytest.raises(RuntimeError,match='pending|duplicate|stale'):
        ledger.commit('gsm8k',0,1)
    with pytest.raises(RuntimeError,match='stale|duplicate'):
        ledger.prepare('gsm8k',0,q,allowed,1)
    assert PredictedQualityBudget(['gsm8k'],fraction=1.).balances['gsm8k']==0.


def test_pending_masks_are_immutable_and_repeated_queries_do_not_earn_credit():
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget
    ledger=PredictedQualityBudget(['gsm8k'],fraction=1.)
    q=torch.tensor([.99,.9,0.]);allowed=torch.tensor([False,True,False])
    first=ledger.prepare('gsm8k',0,q,allowed,1)
    first[0]=True
    assert not ledger.prepare('gsm8k',0,q,allowed,1)[0]
    assert ledger.balances['gsm8k']==0.
    with pytest.raises(RuntimeError,match='Uncommitted'):
        ledger.prepare('gsm8k',1,q,allowed,1)
    with pytest.raises(ValueError,match='masked'):
        ledger.commit('gsm8k',0,0)
    ledger.commit('gsm8k',0,1)


@pytest.mark.parametrize('value',[True,-.1,1.1,float('nan')])
def test_budget_rejects_invalid_fractions(value):
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget
    with pytest.raises(ValueError,match='fraction'):
        PredictedQualityBudget(['gsm8k'],fraction=value)


def budget_config(tmp_path,predictor_case):
    common,predictor,cfg=configure(tmp_path,predictor_case)
    cfg.pop('quality_guard_calibration_margins')
    cfg.pop('quality_guard_margins')
    cfg.update(quality_guard_scope='predicted_budget',quality_budget_fraction=1.,
               quality_budget_calibration_fractions=[0.,.5,1.])
    (tmp_path/'routing.yaml').write_text(yaml.safe_dump(cfg))
    return common,predictor,cfg


def test_budget_calibration_is_train_only_and_new_actor_matches_frozen(tmp_path,predictor_case):
    from wmsched_llm.multinode import routing as r
    common,predictor,cfg=budget_config(tmp_path,predictor_case)
    data=torch.load(tmp_path/'data.pt',weights_only=True)
    model=r._bundle(data,r.sha256(tmp_path/'data.pt'),predictor,'cpu','rssm')
    risks=dict(current=r.fit_latency_risk(data,model),analytic=r.fit_latency_risk(data))
    first=r.calibrate_quality_teacher(data,cfg,risk_models=risks,predictor_bundle=model)
    changed=copy.deepcopy(data)
    for ep in changed['episodes']['validation']:
        ep['quality']=1-ep['quality'];ep['inference_s']*=100
    second=r.calibrate_quality_teacher(changed,cfg,risk_models=risks,predictor_bundle=model)
    assert first==second
    assert first['guard_calibration']['selection_split']=='train'
    report=r.run(r.build_parser().parse_args(common+['--out-dir',str(tmp_path/'trained')]))
    state=torch.load(tmp_path/'trained/best.pt',weights_only=True)
    assert state['config']['quality_budget_fraction']==first['quality_budget_fraction']
    assert state['binding']['quality_guard_scope']=='predicted_budget'
    assert report['validation']['quality_budget_minimum_balance']>=-1e-9
    frozen=r.run(r.build_parser().parse_args(common+['--evaluate-only','--checkpoint',
        str(tmp_path/'trained/best.pt'),'--out-dir',str(tmp_path/'frozen')]))
    for key,value in report['validation'].items():
        if key!='mean_decision_compute_ms':assert frozen['validation'][key]==value
    for name in report['matched_controls']:
        assert report['matched_controls'][name]['validation']['quality_budget_minimum_balance']>=-1e-9
    state['config']['quality_budget_fraction']=.1234
    torch.save(state,tmp_path/'tampered.pt')
    with pytest.raises(ValueError,match='budget|binding|calibration'):
        r.run(r.build_parser().parse_args(common+['--evaluate-only','--checkpoint',
            str(tmp_path/'tampered.pt'),'--out-dir',str(tmp_path/'tampered')]))


def test_budget_actor_features_and_actions_never_read_current_gold(tmp_path,predictor_case):
    from wmsched_llm.multinode import routing as r
    from wmsched_llm.routing.grpo import GRPORouter
    from wmsched_llm.world_model.features import RunningNormalizer
    common,predictor,cfg=budget_config(tmp_path,predictor_case)
    data=torch.load(tmp_path/'data.pt',weights_only=True)
    model=r._bundle(data,r.sha256(tmp_path/'data.pt'),predictor,'cpu','rssm')
    n=len(data['state_names']);k=len(data['actions'])
    norm=RunningNormalizer(n).fit(data['batches']['train']['state'].reshape(-1,n))
    router=GRPORouter(n+3*k+2*len(data['quality_baseline']),k,hidden_dim=8)
    cfg.update(teacher_score_prior=False,latency_risk=False,exploration_epsilon=.8,group_size=2)
    original=data['episodes']['train'][0];altered=copy.deepcopy(original)
    altered['quality']=1-altered['quality']
    results=[r.rollout(router,data,[ep],model,norm,cfg,method='rssm',sampling=True,
        seed=2026,enable_probe=False) for ep in (original,altered)]
    assert torch.equal(results[0][1]['states'],results[1][1]['states'])
    assert torch.equal(results[0][1]['actions'],results[1][1]['actions'])
    rows,_=r.collect_groups(router,data,[original],model,norm,cfg,method='rssm',seed=2026,enable_probe=False)
    for row in rows:
        if row['quality_budget_task_count']==1:
            assert row['quality_budget_before']==0.
        assert row['quality_budget_after']>=-1e-9


def test_warmstart_and_control_execute_the_same_positive_credit_spending_path():
    from tests.test_multinode_routing import setup
    from wmsched_llm.multinode import routing as r
    from wmsched_llm.routing.grpo import GRPORouter
    data,norm,_,_=setup()
    assert len(data['actions'])==3
    for ep in data['episodes']['train']:
        ep['private_requests']=[False]*len(ep['datasets'])
        ep['allowed_nodes']=[[node['id'] for node in data['nodes']] for _ in ep['datasets']]
    for task in data['quality_baseline']:
        data['quality_baseline'][task]=[.6,.9,0.]
    class Forecast:
        def fork(self):return Forecast()
        def predict(self,session):
            q=[.99,.9,0.] if session.env.cursor==0 else [.87,.9,0.]
            return dict(quality_prob=torch.tensor(q),latency_s=torch.tensor([1.,100.,0.]),
                        constraint_prob=torch.tensor([0.,0.,1.]))
        def commit(self,action,feedback):pass
    cfg=dict(method='rssm',quality_guard=True,quality_guard_scope='predicted_budget',
        quality_budget_fraction=1.,enable_probe=False,warmstart_teacher='quality_constrained',
        warmstart_epochs=1,warmstart_learning_rate=.003,warmstart_batch_size=3,seed=2026)
    teacher=dict(training_quality=dict(satisfied=True),prediction_source='world_model',
        multipliers={task:1. for task in data['quality_baseline']},
        reference=dict(frequencies={task:1. for task in data['quality_baseline']}))
    batch=r.teacher_batch(data,Forecast(),norm,cfg,method='rssm',teacher_quality_state=teacher)
    rows=r._control_rows(data,data['episodes']['train'],cfg,teacher_quality_state=teacher,
                         teacher_predictor_bundle=Forecast())
    assert batch['actions'].tolist()==[row['joint_action'] for row in rows]
    assert any(row['quality_budget_delta']<0 for row in rows)
    assert rows[0]['quality_budget_delta']>0
    assert all(row['quality_budget_after']>=-1e-9 for row in rows)
    width=len(data['state_names'])+3*len(data['actions'])+2*len(data['quality_baseline'])
    assert batch['states'].shape[1]==width
    router=GRPORouter(width,len(data['actions']),hidden_dim=8)
    result=r.warmstart_policy(router,batch,cfg)
    assert result['epochs']==1
