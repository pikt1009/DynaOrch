import csv
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

folder = Path(sys.argv[1])
root = folder.parent
source = root / 'wmsched_rsvqa_queue_confirm_20261109/runs/queue_confirm_run_20261109_131107_5377_25486/evaluation/queue'
keys = ['episode', 'step', 'dataset', 'request_id', 'arrival_s', 'deadline_s']
pool = 'Qwen3-0.6B/1.7B/4B/8B BF16'
cohort = 'Common text fixed-residency replay'
records = []
fields = ['cohort', 'method', 'status', 'datasets', 'load', 'parents', 'unique_requests',
          'terminated', 'censored', 'rejected', 'correct_parents', 'on_time_correct_parents',
          'on_time_correct_pct', 'strict_correct_pct', 'p95_s', 'cvar95_s',
          'tests_passed', 'tests_total', 'method_notes', 'source']


def metrics(n, correct, on_time, values):
    latency = np.sort(np.asarray(values, dtype=float))
    assert len(latency) > 0 and len(latency) <= n
    assert np.isfinite(latency).all() and (latency >= 0).all()
    k = math.ceil(.95 * len(latency))
    var = latency[k-1]
    cvar = var + np.maximum(latency-var, 0).mean()/.05
    assert 0 <= on_time <= correct <= n
    return dict(parents=n, terminated=len(latency), censored=n-len(latency), correct_parents=correct,
                on_time_correct_parents=on_time, on_time_correct_pct=f'{100*on_time/n:.6f}',
                strict_correct_pct=f'{100*correct/n:.6f}', p95_s=f'{var:.6f}', cvar95_s=f'{cvar:.6f}')


def emit(cohort, method, status, source_path='', notes='', **data):
    records.append(dict(cohort=cohort, method=method, status=status, source=source_path,
                        method_notes=notes, **data))


reference = pd.read_parquet(folder/'frozen_internal/policy.parquet')
assert len(reference) == 413 and reference.request_id.nunique() == 140
base = json.loads((folder/'matched_text_metrics.json').read_text())
controls = json.loads((folder/'paper_controls_metrics.json').read_text())
lp = json.loads((folder/'online_lp_metrics.json').read_text())
aggregate = dict(base['methods'], **controls, online_lp_adapted=lp)
methods = [
    ('Least-loaded', 'least_loaded_wait', 'Minimum estimated queue wait with predicted completion-time tie-break'),
    ('Analytic queue-aware', 'analytic_quality_queue', 'Expected on-time correctness from analytic E2E estimates and validation-calibrated request-length quality models'),
    ('IRT-Router (local adaptation)', 'irt_router_local', 'Repository 2PL fit on 420 identities with mean training difficulty for unseen prompts'),
    ('MixLLM (local adaptation)', 'mixllm_supervised_local', 'Frozen supervised hashing-embedding gate fit on 392 training identities with a correct candidate'),
    ('Online LP (adapted)', 'online_lp_adapted', 'Projected historical bid-price updates with shared node service budgets and validation-calibrated quality; 11 nonpositive-margin analytic fallbacks'),
    ('DynaOrch fast path (historical checkpoint)', 'frozen_internal/policy', 'Frozen dispatch protocol historical_internal_check; paper_qualified=false'),
]
for name, stem, note in methods:
    path = folder/(stem + '.parquet')
    rows = pd.read_parquet(path)
    pd.testing.assert_frame_equal(rows[keys], reference[keys], check_dtype=False)
    assert rows.quality.isin([0,1]).all() and rows.finish_s.notna().all()
    on_time = rows.quality.eq(1) & rows.latency_s.le(rows.deadline_s)
    assert on_time.eq(rows.joint_satisfied).all()
    numbers = metrics(len(rows), int(rows.quality.sum()), int(on_time.sum()), rows.latency_s)
    from_runner = aggregate['dynaorch_historical' if stem == 'frozen_internal/policy' else stem]
    for key, value in numbers.items():
        assert abs(float(value)-from_runner[key]) <= 1e-6, (stem,key)
    emit(cohort, name, 'completed_profile_replay', str(path),
         f'{note}. {pool}. Two logical nodes. Service outcomes from cached profiles. 121 replay episodes.',
         datasets='GSM8K + MBPP', unique_requests=rows.request_id.nunique(),
         rejected=int(rows.rejected.sum()), **numbers)

emit(cohort, 'BEST-Route', 'pending', 'https://github.com/microsoft/best-route-llm',
     'Needs multi-response BF16 profiles and a proxy reward scorer and multi-head router calibrated for this pool.',
     datasets='GSM8K + MBPP')
decomp = 'Matched text subset allowing decomposition'
emit(decomp, 'HybridFlow', 'pending', 'https://github.com/WanyuGroup/ICML2026_HybridFlow',
     'Needs the matched decomposition-eligible cohort and integrated planner, subtask and summarization records.')
for name in ('Analytic queue-aware', 'DynaOrch fast path'):
    emit(decomp, name, 'pending', notes='Matched decomposition-eligible cohort replay pending.')
emit('Visual cohort', 'Text-only baselines', 'N/A', notes='These variants accept text inputs.', datasets='RSVQA-LR')
emit('Visual cohort', 'DynaOrch fast path', 'pending',
     notes='Full visual routing cohort pending. Historical visual queue results are listed below.', datasets='RSVQA-LR')

# Existing cloud visual data, retained under its measured scope.
summary = json.loads((source/'summary.json').read_text())
assert summary['status'] == 'completed'
requests = json.loads((source/'requests.json').read_text())
request_ids = {row['request_id'] for row in requests}
assert len(request_ids) == len(requests) == 200
arms = {}
for path in sorted(source.glob('*/records.jsonl')):
    result = json.loads((path.parent/'summary.json').read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 200 and {r['request_id'] for r in rows} == request_ids
    assert all(r['status'] == 'completed' and r['response'].strip() for r in rows)
    assert len(rows) == result['requests'] == result['completed_nonempty']
    values = [r['end_to_end_s'] for r in rows]
    assert f'{sorted(values)[189]:.6f}' == f'{result["e2e_completed"]["p95_s"]:.6f}'
    assert len({r['deadline_s'] for r in rows}) == 1
    load, router = path.parent.name.rsplit('_rho', 1)[1].split('_', 1)
    arms.setdefault((load,router), []).append((result,values))
assert len(arms) == 6 and all(len(group) == 6 for group in arms.values())
for (load,router), group in sorted(arms.items()):
    values = [value for _, arm_latency in group for value in arm_latency]
    n = sum(result['requests'] for result,_ in group)
    n_correct = sum(result['correct'] for result,_ in group)
    n_on_time = sum(result['correct_on_time'] for result,_ in group)
    emit('Historical visual live queue', {'fifo':'FIFO', 'sjf':'SJF', 'aging_sjf':'Aging SJF'}[router],
         'historical_measured', str(source),
         'Fixed Qwen3-VL-2B on one GPU with loopback transport. Six repeated arms per load. Accuracy uses the official RSVQA-LR evaluator per Section 4.1.',
         datasets='RSVQA-LR', load=load, unique_requests=len(request_ids), rejected=0,
         **metrics(n,n_correct,n_on_time,values))

test_path = folder/'baselines_pulp33.xml'
test = ET.parse(test_path).getroot()[0].attrib
assert (test['tests'],test['failures'],test['errors'],test['skipped']) == ('33','0','0','0')
emit('Component tests', 'Baselines, baseline fidelity, simulator', 'passed', str(test_path),
     'Replay environment with PuLP 3.3.0 installed in the experiment directory.',
     tests_passed=33, tests_total=33)

output = folder/'DynaOrch_section_4_2.csv'
with output.open('w',newline='',encoding='utf-8') as handle:
    writer = csv.DictWriter(handle,fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
with output.open(newline='',encoding='utf-8') as handle:
    loaded = list(csv.DictReader(handle))
assert len(loaded) == 19
assert sum(r['status'] == 'completed_profile_replay' for r in loaded) == 6
assert sum(r['status'] == 'historical_measured' for r in loaded) == 6
assert all(not r['p95_s'] and not r['on_time_correct_pct'] for r in loaded if r['status'] in {'pending','N/A'})
print(output.read_text(),end='')

