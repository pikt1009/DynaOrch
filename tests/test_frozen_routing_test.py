import copy

import pytest
import torch
import numpy as np
import pandas as pd

from tests.test_routing_replay import episode, catalog
from tests.test_multinode_residual import prepared


def test_explicit_unmeasured_slots_remain_nan_and_cannot_dispatch():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep, cat = episode(), catalog()
    cat['memory_budget_mb'] = 4000.
    ep['outcome_coverage'] = torch.tensor([True, False])
    ep['quality'][:, 1] = torch.nan
    ep['inference_s'][:, 1] = torch.nan
    env = RoutingEnvironment(ep, cat)
    assert env.action_mask().tolist() == [True, False]
    assert torch.isnan(ep['quality'][:, 1]).all()
    with pytest.raises(ValueError, match='Unavailable'):
        env.step(1)
    with pytest.raises(ValueError, match='Unavailable'):
        env.step(1, teacher_only_allow_memory_violation=True)
    assert env.step(0)['quality'] == 1.


def test_partial_mask_is_not_a_license_to_hide_invalid_outcomes():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep = episode()
    ep['outcome_coverage'] = torch.tensor([True, False])
    with pytest.raises(ValueError, match='unmeasured|coverage|NaN'):
        RoutingEnvironment(ep, catalog())
    ep['quality'][:, 1] = torch.nan
    ep['inference_s'][:, 1] = torch.nan
    ep['quality'][0, 0] = torch.nan
    with pytest.raises(ValueError):
        RoutingEnvironment(ep, catalog())


def test_resident_topology_must_have_every_deployed_outcome():
    from wmsched_llm.multinode.session import MultiNodeSession
    data = prepared()
    ep = copy.deepcopy(data['episodes']['validation'][0])
    width = len(data['catalog']['registry'])
    ep['outcome_coverage'] = torch.ones(width, dtype=torch.bool)
    missing = data['nodes'][0]['instances'][0]
    ep['outcome_coverage'][missing] = False
    ep['quality'][:, missing] = torch.nan
    ep['inference_s'][:, missing] = torch.nan
    with pytest.raises(ValueError, match='resident|deployed|coverage'):
        MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])


def test_legacy_missing_outcomes_still_fail_without_explicit_coverage():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep = episode()
    ep['quality'][0, 1] = torch.nan
    with pytest.raises(ValueError):
        RoutingEnvironment(ep, catalog())


def test_trace_windows_exclude_terminal_observations_and_are_deterministic():
    from wmsched_llm.multinode.heldout_inputs import unused_trace_windows
    timestamps = np.arange(1000, dtype=float)
    first = unused_trace_windows(timestamps, np.arange(1000), {32, 33}, 32, 5, 2026)
    second = unused_trace_windows(timestamps, np.arange(1000), {32, 33}, 32, 5, 2026)
    assert first == second
    flat = [i for window in first for i in window]
    assert len(flat) == len(set(flat)) == 5 * 33
    assert not set(flat) & {32, 33}
    with pytest.raises(ValueError, match='enough|window'):
        unused_trace_windows(timestamps, np.arange(33), {32}, 32, 1, 2026)


def heldout_tables(data, count=5):
    requests, outcomes = [], []
    deployed = {a['instance_key'] for a in data['actions'] if a['kind'] == 'dispatch'}
    for i in range(count):
        row = dict(dataset='gsm8k', split='test', request_id=f'heldout-{i}', input_tokens=100.,
                   predicted_output_tokens=136, probe_latency_ms=500., probe_eligible=True)
        row.update({f'prob_{k}': .2 for k in range(5)})
        row.update({f'stage2_{k}': .2 for k in range(5)})
        requests.append(row)
        for name in sorted(deployed):
            outcomes.append(dict(dataset='gsm8k', split='test', request_id=row['request_id'],
                instance_key=name, inference_latency_ms=1000., task_score=1.))
    return pd.DataFrame(requests), pd.DataFrame(outcomes)


def test_test_episodes_keep_full_request_coverage_and_unmeasured_nan():
    from wmsched_llm.multinode.heldout_inputs import build_test_episodes
    data = prepared()
    requests, outcomes = heldout_tables(data)
    episodes, audit = build_test_episodes(data, requests, outcomes,
        windows=[list(range(5)), list(range(5, 10))], timestamps=np.arange(10, dtype=float),
        service_s=2., length=4, loads=(.6, .9, 1.2), deadline_s=15., seed=2026)
    assert len(episodes) == 6
    for load in (.6, .9, 1.2):
        selected = [e for e in episodes if e['offered_load'] == load]
        assert sorted(r for e in selected for r in e['request_ids']) == sorted(requests.request_id)
        assert [len(e['context']) for e in selected] == [4, 1]
    for ep in episodes:
        assert ep['arrivals'].shape == (len(ep['context']) + 1,)
        assert torch.isnan(ep['quality'][:, ~ep['outcome_coverage']]).all()
        assert not torch.isnan(ep['quality'][:, ep['outcome_coverage']]).any()
    assert audit['requests_per_load'] == 5 and audit['rows'] == 15
    broken = outcomes.iloc[1:].copy()
    with pytest.raises(ValueError, match='coverage|candidate'):
        build_test_episodes(data, requests, broken, windows=[list(range(5)), list(range(5,10))],
            timestamps=np.arange(10, dtype=float), service_s=2., length=4,
            loads=(.6,), deadline_s=15., seed=2026)


def test_request_order_and_actor_context_do_not_depend_on_gold_quality():
    from wmsched_llm.multinode.heldout_inputs import build_test_episodes
    data = prepared()
    requests, outcomes = heldout_tables(data)
    kwargs = dict(windows=[list(range(5)), list(range(5,10))], timestamps=np.arange(10,dtype=float),
                  service_s=2., length=4, loads=(.6,), deadline_s=15., seed=2026)
    a, _ = build_test_episodes(data, requests, outcomes, **kwargs)
    changed = outcomes.copy()
    changed['task_score'] = 0.
    changed['inference_latency_ms'] *= 3
    b, _ = build_test_episodes(data, requests, changed, **kwargs)
    for first, second in zip(a,b):
        assert first['request_ids'] == second['request_ids']
        assert torch.equal(first['context'], second['context'])
        assert torch.equal(first['arrivals'], second['arrivals'])


def test_test_lengths_use_the_original_clipped_training_units():
    from wmsched_llm.multinode.heldout_inputs import build_test_episodes
    data = prepared()
    requests, outcomes = heldout_tables(data, 1)
    requests['input_tokens'] = 4096
    requests['predicted_output_tokens'] = 1024
    episodes, _ = build_test_episodes(data, requests, outcomes, windows=[[0, 1]],
        timestamps=np.arange(2, dtype=float), service_s=2., length=32, loads=(.6,), deadline_s=15., seed=2026)
    assert episodes[0]['context'][0, 7:9].tolist() == [1., 1.]


def test_semantic_extension_is_explicit_normalized_and_does_not_change_original():
    from types import SimpleNamespace
    from wmsched_llm.multinode.heldout_policy import extend_test_semantics
    original = SimpleNamespace(semantic_bank=dict(keys=[('gsm8k','train','old')],
        embeddings=torch.tensor([[1.,0.]]),stage1_sha256='encoder'),
        semantic_index={('gsm8k','old'):0})
    bank = dict(keys=[('gsm8k','test','new')], embeddings=torch.tensor([[0.,1.]]),
        stage1_sha256='encoder', cache_signature={'inputs':['a','b','encoder']},cache_sha256='cache')
    extended = extend_test_semantics(original,bank)
    assert extended.semantic_index[('gsm8k','new')] == 1
    assert ('gsm8k','new') not in original.semantic_index
    assert original.semantic_bank['embeddings'].shape == (1,2)
    with pytest.raises(ValueError,match='overlap|split'):
        extend_test_semantics(original,dict(bank,keys=[('gsm8k','test','old')]))
    with pytest.raises(ValueError,match='normalized|semantic'):
        extend_test_semantics(original,dict(bank,embeddings=torch.tensor([[0.,2.]])))


def test_real_frozen_binding_restore_rejects_edited_threshold_and_risk():
    import os
    from pathlib import Path
    from wmsched_llm.multinode.heldout_policy import restore_policy, frozen_binding
    root = os.environ.get('FROZEN_TEST_PROJECT')
    if not root:
        pytest.skip('Local received artifact integration test')
    root = Path(root)
    from wmsched_llm.multinode.heldout_inputs import verify_bundle, DATASET
    _,manifest = verify_bundle(root.parent)
    data=torch.load(root/DATASET,map_location='cpu',weights_only=True)
    policy=next(p for p in manifest['policies'] if p['method']=='rssm' and p['seed']==2026)
    restored=restore_policy(root,manifest,data,policy,'cpu',{})
    saved=restored['saved']
    assert frozen_binding(saved,data,restored['predictor']) == saved['binding']
    bad=copy.deepcopy(saved)
    bad['config']['quality_budget_fraction']=.5 if saved['config']['quality_budget_fraction']!=.5 else 1.
    assert frozen_binding(bad,data,restored['predictor']) != saved['binding']
    bad=copy.deepcopy(saved)
    bad['latency_risk_state']['current']['groups'][next(iter(bad['latency_risk_state']['current']['groups']))][0]+=1.
    assert frozen_binding(bad,data,restored['predictor']) != saved['binding']
    assert not restored['router'].training
    assert all(not p.requires_grad for p in restored['router'].parameters())


def test_validation_comparison_detects_action_or_probe_drift_but_not_runtime():
    from wmsched_llm.multinode.heldout import compare_validation
    frame=pd.DataFrame([dict(episode=0,step=0,dataset='gsm8k',request_id='x',
        joint_action=1,node_id='node',used_probe=False,probe_attempted=False,quality=1.,
        joint_satisfied=1.,latency_s=2.,decision_compute_ms=1.)])
    rows=frame.to_dict('records')
    rows[0]['decision_compute_ms']=100.
    assert compare_validation(rows,frame)['decisions_match']
    rows[0]['joint_action']=0
    with pytest.raises(ValueError,match='validation|reproduc'):
        compare_validation(rows,frame)


def test_quality_report_cannot_turn_global_average_into_task_zero_decline():
    from wmsched_llm.multinode.heldout import quality_report
    reference={'gsm8k': {'samples':2,'correct':2}, 'mbpp':{'samples':2,'correct':1}}
    rows=[{'dataset':'gsm8k','quality':1.},{'dataset':'gsm8k','quality':1.},
          {'dataset':'mbpp','quality':0.},{'dataset':'mbpp','quality':0.}]
    result=quality_report(rows,reference)
    assert not result['satisfied']
    assert result['per_task']['gsm8k']['satisfied']
    assert not result['per_task']['mbpp']['satisfied']
