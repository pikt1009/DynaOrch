"""Export matched records after independently checking every metric and key."""
import argparse
import csv
import json
import math
from pathlib import Path

import pandas as pd


KEYS = ['episode','step','dataset','request_id','arrival_s','deadline_s']
TEXT = (
    ('Least-loaded','least_loaded_wait','Shortest estimated queue wait'),
    ('Analytic queue-aware','analytic_quality_queue','Estimated quality and analytic queue latency'),
    ('IRT-Router (local adaptation)','irt_router_local','2PL with training-mean difficulty for unseen requests'),
    ('MixLLM (local adaptation)','mixllm_supervised_local','Supervised frozen hashing-embedding router'),
    ('BEST-Route (adapted)','best_route_adapted','Frozen local model-and-count heads with one or three samples'),
    ('Online LP (adapted)','online_lp_adapted','Validation-calibrated rewards and local bid-price updates'),
    ('DynaOrch fast path (historical checkpoint)','frozen_internal/policy','Historical dispatch checkpoint; internal check'),
)
SUBSET = (
    ('Analytic queue-aware','hybrid_subset_analytic','Historical replay restricted to the matched GSM8K cohort'),
    ('DynaOrch fast path (historical checkpoint)','hybrid_subset_dynaorch_frozen','Historical checkpoint restricted to the matched GSM8K cohort'),
    ('HybridFlow (adapted)','hybridflow_adapted','Measured stages with frozen standalone routing, dependency-aware FIFO queue replay'),
)
VISUAL = (
    ('fixed_2b','Fixed Qwen3-VL-2B'),
    ('fixed_4b','Fixed Qwen3-VL-4B'),
    ('least_loaded','Least-loaded'),
    ('analytic_queue_aware','Analytic queue-aware'),
    ('world_model_routing','DynaOrch visual routing prototype'),
)


def stats(frame):
    if frame.empty or frame[KEYS].isna().any().any() or frame[['episode','step']].duplicated().any():
        raise ValueError('Every offered parent must have one unique matched replay key')
    if not frame.quality.isin([0,1]).all() or frame.finish_s.isna().any():
        raise ValueError('Expected binary scores and terminal times')
    correct = frame.quality.eq(1)
    ontime = correct & frame.latency_s.le(frame.deadline_s)
    if not ontime.eq(frame.joint_satisfied).all():
        raise ValueError('Reported and recomputed on-time labels differ')
    values = sorted(frame.latency_s)
    if not all(math.isfinite(value) and value>=0 for value in values):
        raise ValueError('Nonfinite or negative latency')
    n = len(values)
    q95 = values[math.ceil(.95*n)-1]
    cvar = q95 + math.fsum(max(0,value-q95) for value in values)/(.05*n)
    return dict(parents=n, unique_requests=frame.request_id.nunique(), terminated=n, censored=0,
                rejected=int(frame.rejected.sum()), correct_parents=int(correct.sum()),
                on_time_correct_parents=int(ontime.sum()), on_time_correct_pct=round(100*ontime.mean(),6),
                strict_correct_pct=round(100*correct.mean(),6), p95_s=round(q95,6), cvar95_s=round(cvar,6))


def matched(folder, specs, reference, ready):
    for name, stem, notes in specs:
        path = folder/f'{stem}.parquet'
        if ready and not path.exists():
            continue
        rows = pd.read_parquet(path)
        pd.testing.assert_frame_equal(rows[KEYS],reference[KEYS],check_dtype=False,rtol=0,atol=0)
        yield name, path, notes, rows


def visual_records(folder, stem, cohort, expected_parents, expected_requests, ready):
    path = folder/f'{stem}.parquet'
    if ready and not path.exists():
        return
    records = pd.read_parquet(path)
    reference = records.loc[records.method=='fixed_2b',KEYS].reset_index(drop=True)
    assert (len(reference),reference.request_id.nunique()) == (expected_parents,expected_requests)
    reported = pd.read_csv(folder/('visual42_test_metrics.csv' if stem=='visual42_test_decisions' else 'visual42_pilot_metrics.csv'))
    for key,name in VISUAL:
        rows = records.loc[records.method==key].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[KEYS], reference, rtol=0, atol=0)
        for load in ('all', *sorted(rows.load.unique())):
            selected = rows if load=='all' else rows[rows.load==load]
            numbers = stats(selected)
            original = reported[(reported.method==key)&(reported.load.astype(str)==str(load))]
            assert len(original)==1
            for col,value in numbers.items():
                if col=='unique_requests':
                    continue
                assert abs(float(original.iloc[0][col])-value)<1.01e-6, (stem,key,col)
            yield dict(cohort=cohort,dataset='RSVQA-LR',method=name,load=load,status='measured_profile_replay',
                       paper_qualified=False,deadline_s=float(selected.deadline_s.iloc[0]),
                       method_notes='Paired 2B/4B BF16 profiles; two logical FIFO endpoints; no transport',
                       source=str(path),**numbers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--ready-only',action='store_true')
    args = parser.parse_args()
    folder = args.folder
    text_ref = pd.read_parquet(folder/'frozen_internal/policy.parquet')
    sub_ref = pd.read_parquet(folder/'hybrid_subset_analytic.parquet')
    results = []
    text_load = {int(index): value for index, value in json.loads((folder/'text_episode_loads.json').read_text()).items()}
    assert len(text_ref)==413 and text_ref.request_id.nunique()==140
    assert len(sub_ref)==344 and sub_ref.request_id.nunique()==112
    for cohort,specs,ref in (
        ('Fixed residency text',TEXT,text_ref),
        ('Decomposition cohort',SUBSET,sub_ref),
    ):
        for method,path,notes,rows in matched(folder,specs,ref,args.ready_only):
            if cohort == 'Fixed residency text':
                author_load = rows.episode.map(text_load)
                assert author_load.notna().all()
                subsets = [('GSM8K + MBPP','all',rows), ('GSM8K','all',rows[rows.dataset=='gsm8k']),
                           ('MBPP','all',rows[rows.dataset=='mbpp'])]
                subsets.extend(('GSM8K + MBPP',load,rows[author_load==load]) for load in sorted(set(text_load.values())))
            else:
                subsets = [('GSM8K','all',rows)]
            for dataset,load,selected in subsets:
                results.append(dict(cohort=cohort,dataset=dataset,method=method,load=load,
                                    status='measured_profile_replay',paper_qualified=False,deadline_s=15,
                                    method_notes=notes,source=str(path),**stats(selected)))
    results.extend(visual_records(folder,'visual42_decisions','Visual routing validation replay',1200,200,args.ready_only))
    results.extend(visual_records(folder,'visual42_test_decisions','Visual routing official test replay',480,80,args.ready_only))
    results = pd.DataFrame(results)
    if not args.ready_only:
        assert len(results)==75
    assert not results[['cohort','dataset','method','load']].duplicated().any()
    output = folder/('DynaOrch_section_4_2_verified_partial.csv' if args.ready_only else 'DynaOrch_section_4_2_verified.csv')
    temporary = output.with_suffix('.tmp')
    results.to_csv(temporary,index=False,encoding='utf-8-sig',quoting=csv.QUOTE_MINIMAL)
    verified = pd.read_csv(temporary)
    assert len(verified)==len(results) and verified.on_time_correct_pct.notna().all()
    temporary.replace(output)
    print(f'{len(verified)} verified rows')
    print(output.name)


if __name__=='__main__':
    main()
