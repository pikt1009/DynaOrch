import copy

import numpy as np
import pytest
import torch

from tests.test_multinode_predictor import predictor_case
from tests.test_matched_predictors import sources


def test_exact_work_bound_preserves_per_task_quality_and_authorization():
    from wmsched_llm.multinode.train_opportunity import work_bound
    costs=np.array([[1.,5.],[1.,4.],[2.,8.],[2.,7.]])
    quality=np.array([[0.,1.],[1.,1.],[0.,1.],[1.,1.]])
    allowed=np.ones((4,2),dtype=bool)
    allowed[2,0]=False
    result=work_bound(costs,quality,allowed,['a','a','b','b'],np.array([1,1,1,1]))
    assert result['optimal']
    assert result['minimum_work_s']==pytest.approx(16.)
    assert result['reference_work_s']==pytest.approx(24.)
    assert result['required_correct']=={'a':2,'b':2}
    assert result['achieved_correct']=={'a':2,'b':2}
    assert result['oracle_is_executable_policy'] is False
    assert 'actions' not in result


@pytest.mark.parametrize('bad', ['quality','cost','reference','empty'])
def test_work_bound_rejects_invalid_inputs(bad):
    from wmsched_llm.multinode.train_opportunity import work_bound
    costs=np.ones((2,2));quality=np.ones((2,2));allowed=np.ones((2,2),dtype=bool)
    ref=np.array([0,0])
    if bad=='quality':quality[0,0]=.5
    if bad=='cost':costs[0,0]=np.nan
    if bad=='reference':allowed[0,0]=False
    if bad=='empty':allowed[0]=False
    with pytest.raises(ValueError):work_bound(costs,quality,allowed,['a','a'],ref)


class TrainOnlyDict(dict):
    def __getitem__(self,key):
        if key!='train':
            raise AssertionError('Validation data was accessed')
        return super().__getitem__(key)


def test_audit_reads_train_only_and_preserves_inputs(tmp_path,predictor_case):
    from wmsched_llm.multinode.train_opportunity import audit
    data,dataset,donor,paths=sources(tmp_path,predictor_case)
    before=copy.deepcopy(data['batches']['train'])
    before_quality=data['episodes']['train'][0]['quality'].clone()
    data['episodes']=TrainOnlyDict(train=data['episodes']['train'])
    data['batches']=TrainOnlyDict(train=data['batches']['train'])
    result=audit(data,dataset,donor)
    assert result['split']=='train' and result['validation_evaluated'] is False
    assert result['weights_updated'] is False
    assert result['quality_floor_changed'] is False
    assert result['gpu_retraining_justified'] is False
    assert result['bounds']['authorized']['minimum_work_s'] <= result['bounds']['guarded']['minimum_work_s']+1e-6
    assert result['requests']>0
    assert torch.equal(before_quality,data['episodes']['train'][0]['quality'])
    assert all(torch.equal(value,data['batches']['train'][key]) for key,value in before.items())


def test_audit_accepts_partial_test_scores_but_counts_only_strict_success(tmp_path,predictor_case):
    from wmsched_llm.multinode.train_opportunity import audit
    data,dataset,donor,_=sources(tmp_path,predictor_case)
    for ep in data['episodes']['train']:
        ep['quality'].fill_(.5)
    result=audit(data,dataset,donor)
    assert all(v==0 for v in result['bounds']['authorized']['required_correct'].values())


@pytest.mark.parametrize('score',[float('nan'),-.1,1.1])
def test_audit_rejects_invalid_raw_scores(tmp_path,predictor_case,score):
    from wmsched_llm.multinode.train_opportunity import audit
    data,dataset,donor,_=sources(tmp_path,predictor_case)
    data['episodes']['train'][0]['quality'].fill_(score)
    with pytest.raises(ValueError,match='finite|range'):
        audit(data,dataset,donor)


def test_audit_requires_carry_rssm_reference_not_a_relabelled_control(tmp_path,predictor_case):
    from wmsched_llm.multinode.train_opportunity import audit
    from wmsched_llm.multinode.matched_predictors import compose
    data,dataset,donor,paths=sources(tmp_path,predictor_case)
    compose(dataset,donor,paths['mlp_capacity'],tmp_path/'shared',method='mlp_capacity')
    with pytest.raises(ValueError,match='RSSM|kind|carry'):
        audit(data,dataset,tmp_path/'shared/best.pt')


@pytest.mark.parametrize('config', [
    dict(quality_guard=True),
    dict(quality_guard=True,quality_guard_scope='predicted_margin'),
    dict(quality_guard=True,quality_guard_scope='predicted_runner_up',probe_mode='decision_sensitive'),
])
def test_audit_rejects_other_guard_or_probe_protocols(tmp_path,predictor_case,config):
    from wmsched_llm.multinode.train_opportunity import audit
    data,dataset,donor,_=sources(tmp_path,predictor_case)
    with pytest.raises(ValueError,match='scope|probe|protocol'):
        audit(data,dataset,donor,routing_config=config)


def test_audit_rejects_mislabeled_and_unmatched_forecast_controls(tmp_path,predictor_case):
    from wmsched_llm.multinode.train_opportunity import audit
    data,dataset,donor,paths=sources(tmp_path,predictor_case)
    for name in ('mlp_capacity','rssm_reset'):
        with pytest.raises(ValueError,match='control|kind|history'):
            audit(data,dataset,donor,comparison_checkpoints={name:donor})
    other=torch.load(paths['mlp_capacity'],weights_only=True)
    other['config']['training_seed']=2027
    torch.save(other,tmp_path/'different_seed.pt')
    with pytest.raises(ValueError,match='budget|seed'):
        audit(data,dataset,donor,comparison_checkpoints={'mlp_capacity':tmp_path/'different_seed.pt'})
