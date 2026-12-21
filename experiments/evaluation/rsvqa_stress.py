#!/usr/bin/env python3
"""
Experiment B: RSVQA-LR Official Test Tight-Deadline & Bursty Remote-Sensing Stress
Uses the strictly zero-leakage locked visual controller (C=0.25, trained on fit+cal,
selected on val_queue) on the disjoint official RSVQA-LR test cohort (n=480, 80 unique items).
Evaluates:
  - Fixed VL-2B
  - Fixed VL-4B
  - Least-loaded
  - Analytic queue-aware
  - DynaOrch (vision, locked C=0.25)
across deadlines D in {0.25, 0.5, 1.0, 2.0, 30.0} s and arrival compression {1x, 3x, 5x}.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from wmsched_llm.multinode.session import MultiNodeSession
from visual import make_features, run_visual_s32
from visual42_official_prepare import correct as rsvqa_correct, episode as build_ep
from visual42_test_replay import test_inputs


def summarize_visual(df: pd.DataFrame, deadline_s: float) -> dict:
    n = len(df)
    lat = df['latency_s'].to_numpy(dtype=float)
    q = df['quality'].to_numpy(dtype=float)
    ot = ((q >= 0.5) & (lat <= deadline_s)).astype(float)
    st = (q >= 0.5).astype(float)
    dv = (lat > deadline_s).astype(float)
    k_tail = max(1, int(np.ceil(0.05 * n)))
    cvar95 = float(np.sort(lat)[-k_tail:].mean())
    p95 = float(np.quantile(lat, 0.95, method='nearest'))
    act = df['action'].value_counts().to_dict()
    return dict(
        n=int(n),
        ot_pct=round(100.0 * float(ot.mean()), 4),
        st_pct=round(100.0 * float(st.mean()), 4),
        dv_pct=round(100.0 * float(dv.mean()), 4),
        mean_lat_s=round(float(lat.mean()), 4),
        p95_s=round(p95, 4),
        cvar95_s=round(cvar95, 4),
        n_2b=int(act.get(0, 0)),
        n_4b=int(act.get(1, 0)),
        mean_ms=round(float(df['decision_ms'].mean()), 4) if 'decision_ms' in df.columns else 0.0,
    )


def scale_traces(traces: dict, deadline_s: float, speed_mult: float) -> dict:
    out = {}
    for k, ep in traces.items():
        ep_m = dict(ep)
        arr = ep['arrivals'].clone().float()
        t0 = arr[0].clone()
        ep_m['arrivals'] = t0 + (arr - t0) / float(speed_mult)
        ctx = ep['context'].clone()
        ctx[:, 9] = float(deadline_s)
        ep_m['context'] = ctx
        out[k] = ep_m
    return out


def run_baseline(name: str, traces: dict, vdata: dict, q_map: dict, deadline_s: float) -> pd.DataFrame:
    rows = []
    for trace_name, ep in traces.items():
        sess = MultiNodeSession(ep, vdata['catalog'], vdata['nodes'], vdata['config'])
        while not sess.env.done:
            t0 = time.perf_counter()
            sess.begin_decision(enable_probe=False)
            t = sess.env.cursor
            rid = ep['request_ids'][t]
            w0, w1 = float(sess.env.node_state(0)[1]), float(sess.env.node_state(1)[1])
            est = sess.env.estimates()
            l0, l1 = float(est[(0, 0)]), float(est[(1, 1)])
            if name == 'Fixed VL-2B':
                act = 0
            elif name == 'Fixed VL-4B':
                act = 1
            elif name == 'Least-loaded':
                act = 0 if (w0, l0) <= (w1, l1) else 1
            elif name == 'Analytic':
                qh = q_map[rid]
                s0 = float(qh[0]) * float(expit((deadline_s - l0) / max(0.05, 0.1 * deadline_s)))
                s1 = float(qh[1]) * float(expit((deadline_s - l1) / max(0.05, 0.1 * deadline_s)))
                act = 0 if (s0, -l0) >= (s1, -l1) else 1
            else:
                raise ValueError(name)
            dms = (time.perf_counter() - t0) * 1000.0
            row = sess.step(act)
            rows.append(dict(row, episode=trace_name, method=name, decision_ms=dms))
        sess.env.drain()
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(2)
    sec_old = Path('/root/autodl-tmp/dynaorch_section42_8gNW0q')
    outdir = Path(__file__).resolve().parent

    pairs = json.loads((sec_old / 'visual_profile_pairs.json').read_text())
    fit = [r for r in pairs['train'] if r['profile_group'] == 'fit']
    cal = [r for r in pairs['train'] if r['profile_group'] == 'calibration']
    train_all = fit + cal

    cohort, locked = test_inputs()
    vdata = torch.load(sec_old / 'visual42_official_replay.pt', weights_only=True)

    # Zero-leakage training on train_all with locked C=0.25 (selected on val_queue)
    X_tr, vec, sc = make_features(train_all)
    y2_tr = np.array([rsvqa_correct(r, '2b') for r in train_all])
    y4_tr = np.array([rsvqa_correct(r, '4b') for r in train_all])
    m2 = LogisticRegression(C=0.25, max_iter=500).fit(X_tr, y2_tr)
    m4 = LogisticRegression(C=0.25, max_iter=500).fit(X_tr, y4_tr)

    svc_2b = np.array([r['profiles']['2b']['request_s'] for r in train_all])
    svc_4b = np.array([r['profiles']['4b']['request_s'] for r in train_all])
    fit_iv = torch.cat([ep['arrivals'][:-1].diff().float() for ep in vdata['episodes']['train']]).clamp_min(0.01)
    svc_pool = torch.tensor(np.stack([svc_2b, svc_4b], axis=1), dtype=torch.float32)
    q_pool = torch.tensor(np.stack([y2_tr, y4_tr], axis=1), dtype=torch.float32)

    profs = {}
    with (sec_old / 'visual42_test_profiles.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            profs[(row['request_id'], row['model_key'])] = row
    for key, row in cohort.items():
        row['profiles'] = {m: profs[key, m] for m in ('2b', '4b')}

    tids = {r['request_id'] for r in fit}
    lengths = {}
    with (Path(pairs['sources']['train']) / 'observations.jsonl').open() as handle:
        for rec in map(json.loads, handle):
            if rec['model_key'] == '2b' and rec['request_id'] in tids:
                lengths.setdefault(rec['question_type'], []).append(rec['output_tokens'])
    prior = {k: sum(v) / len(v) for k, v in lengths.items()}
    meta_2b = {k: profs[k, '2b'] for k in cohort}
    base_traces = {
        arm['arm_id']: build_ep([cohort[r['request_id']] for r in rows], rows, meta_2b, prior, arm['nominal_rho'])
        for arm, rows in locked
    }

    test_list = list(cohort.values())
    for r in test_list:
        if 'input_bytes' not in r:
            r['input_bytes'] = profs[(r['request_id'], '2b')].get('input_bytes', 0)
    X_te, _, _ = make_features(test_list, vec, sc)
    p2_t = m2.predict_proba(X_te)[:, 1]
    p4_t = m4.predict_proba(X_te)[:, 1]
    q_map_test = {r['request_id']: np.array([p2_t[i], p4_t[i]], dtype=np.float32) for i, r in enumerate(test_list)}

    results = []
    for speed_mult in [1.0, 3.0, 5.0]:
        for dl_s in [0.25, 0.5, 1.0, 2.0, 30.0]:
            tr = scale_traces(base_traces, dl_s, speed_mult)
            for bname in ['Fixed VL-2B', 'Fixed VL-4B', 'Least-loaded', 'Analytic']:
                dfb = run_baseline(bname, tr, vdata, q_map_test, dl_s)
                sm = summarize_visual(dfb, dl_s)
                results.append(dict(method=bname, compression=f'{int(speed_mult)}x', deadline_s=dl_s, **sm))
            dfd, _ = run_visual_s32(tr, q_map_test, vdata, fit_iv, svc_pool, q_pool)
            sd = summarize_visual(dfd, dl_s)
            results.append(dict(method='DynaOrch (vision)', compression=f'{int(speed_mult)}x', deadline_s=dl_s, **sd))
            print(f'[{int(speed_mult)}x D={dl_s:>4}s] DynaOrch OT={sd["ot_pct"]:.2f}% DV={sd["dv_pct"]:.2f}% P95={sd["p95_s"]:.3f}s (2B/4B={sd["n_2b"]}/{sd["n_4b"]})', flush=True)

    df_out = pd.DataFrame(results)
    df_out.to_csv(outdir / 'rsvqa_stress.csv', index=False)
    (outdir / 'rsvqa_stress.json').write_text(json.dumps(results, indent=2))
    print('DONE RSVQA STRESS:', len(df_out), 'rows')


if __name__ == '__main__':
    main()
