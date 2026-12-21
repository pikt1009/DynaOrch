"""
Section 3.2 DynaOrch Fast-Path Controller (RSVQA-LR Visual Cohort)
Strictly zero-leakage:
  - Cheap arrival-time quality estimator (question_type + TF-IDF prompt + length/bytes)
    is trained strictly on `train_fit + train_cal` (600 unique requests).
  - Hyperparameter C is selected strictly on `validation_queue` (1200 arrivals).
  - Locked visual controller is evaluated once on the disjoint official `test` cohort
    (480 arrivals / 80 unique requests).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from wmsched_llm.multinode.session import MultiNodeSession
from matched_text import summary
from visual42_official_prepare import correct as rsvqa_correct, episode as build_ep
from visual42_test_replay import test_inputs


KEYS = ['episode', 'step', 'dataset', 'request_id', 'arrival_s', 'deadline_s']
QTYPES = ['comp', 'count', 'presence', 'rural_urban']


def make_features(rows, vec=None, sc=None):
    texts = [f"qtype_{r['question_type']} {r.get('question') or r.get('prompt') or ''}" for r in rows]
    if vec is None:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200)
        Xt = vec.fit_transform(texts)
    else:
        Xt = vec.transform(texts)
    num = np.array(
        [
            [1.0 if r['question_type'] == qt else 0.0 for qt in QTYPES]
            + [
                len((r.get('question') or r.get('prompt') or '').split()),
                float(r.get('input_bytes', 0)) / 1e5,
            ]
            for r in rows
        ],
        dtype=float,
    )
    if sc is None:
        sc = StandardScaler().fit(num)
    Xn = csr_matrix(sc.transform(num))
    return hstack([Xt, Xn]), vec, sc


def run_visual_s32(
    traces: dict,
    q_map: dict,
    vdata: dict,
    fit_iv: torch.Tensor,
    svc_pool: torch.Tensor,
    q_pool: torch.Tensor,
    *,
    H: int = 4,
    N: int = 32,
    w_L: float = 0.08,
    eta: float = 0.35,
    lam0: float = 0.40,
    delta_dl: float = 0.05,
    beta_b: float = 0.85,
    eta_lam: float = 0.05,
    future_w: float = 0.25,
    seed: int = 2026,
    is_val_dict: bool = False,
):
    rows = []
    decision_ms_list = []
    svc_mean = svc_pool.mean(0)
    svc_res = [svc_pool[:, i] - svc_mean[i] for i in range(2)]

    for trace_name, ep in traces.items():
        sess = MultiNodeSession(ep, vdata['catalog'], vdata['nodes'], vdata['config'])
        gen = torch.Generator().manual_seed(seed)
        bias_s = torch.zeros(2)
        lam_dl = float(lam0)
        pending = []

        while not sess.env.done:
            t0 = time.perf_counter()
            t = sess.env.cursor
            now_s = float(ep['arrivals'][t])

            still, viols = [], []
            for fin_s, a_old, pred_l, obs_l, dl_old in pending:
                if fin_s <= now_s:
                    bias_s[a_old] = beta_b * bias_s[a_old] + (1.0 - beta_b) * (obs_l - pred_l)
                    viols.append(1.0 if obs_l > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pred_l, obs_l, dl_old))
            pending = still
            if viols:
                lam_dl = max(0.0, min(2.0, lam_dl + eta_lam * (sum(viols) / len(viols) - delta_dl)))

            sess.begin_decision(enable_probe=False)
            deadline = float(ep['context'][t, 9])
            rid = ep['request_ids'][t]
            q_hat = torch.tensor(q_map[rid], dtype=torch.float32)

            w0, w1 = float(sess.env.node_state(0)[1]), float(sess.env.node_state(1)[1])
            est = sess.env.estimates()
            l_est = torch.tensor([est[(0, 0)], est[(1, 1)]], dtype=torch.float32)
            l_hat = (l_est + bias_s).clamp_min(0.01)

            base_work = torch.tensor([w0, w1], dtype=torch.float32).repeat(N, 1)
            hist_iv = (
                ep['arrivals'][max(0, t - 8): t + 1].diff().float().clamp_min(0.01)
                if t > 0
                else fit_iv
            )
            dt = hist_iv[torch.randint(len(hist_iv), (N, H - 1), generator=gen)]
            spans = dt.cumsum(1)
            s_idx = torch.randint(len(svc_pool), (N, H - 1), generator=gen)
            fut_svc = svc_pool[s_idx]
            fut_q = q_pool[s_idx]
            u_quant = (torch.arange(N, dtype=torch.float32) + 0.5) / N
            draws = u_quant[torch.randperm(N, generator=gen)]

            sw = torch.tensor([1.0 - future_w] + [future_w / (H - 1)] * (H - 1))
            vals = []
            for a in (0, 1):
                e0 = svc_res[a][(draws * len(svc_res[a])).long().clamp_max(len(svc_res[a]) - 1)]
                lat0 = (l_hat[a] + e0).clamp_min(float(base_work[0, a]) + 0.01)
                work = base_work.clone()
                work[:, a] = lat0
                all_lat = [lat0]
                all_q = [q_hat[a].expand(N)]
                for step in range(H - 1):
                    el = spans[:, step: step + 1]
                    rem = (work - el).clamp_min(0.0)
                    cand_lat = rem + fut_svc[:, step]
                    p_ot = torch.sigmoid((deadline - cand_lat) / max(0.05, 0.1 * deadline))
                    cv = fut_q[:, step] * p_ot - w_L * (cand_lat / deadline).clamp_max(4.0)
                    ch = cv.argmax(dim=1)
                    ch_lat = cand_lat.gather(1, ch[:, None]).squeeze(1)
                    ch_q = fut_q[:, step].gather(1, ch[:, None]).squeeze(1)
                    for ni in (0, 1):
                        mn = ch == ni
                        if mn.any():
                            work[mn, ni] = el[mn, 0] + ch_lat[mn]
                    all_lat.append(ch_lat)
                    all_q.append(ch_q)

                L_mat = torch.stack(all_lat, dim=1)
                Q_mat = torch.stack(all_q, dim=1)
                p_ot_m = (L_mat <= deadline).float()
                U_bar = ((Q_mat * p_ot_m - w_L * (L_mat / deadline).clamp_max(4.0)) * sw[None, :]).sum(1).mean()
                C_dl = ((1.0 - p_ot_m) * sw[None, :]).sum(1).mean()
                flat_L = L_mat.reshape(-1)
                cvar95 = torch.topk(flat_L, max(1, int(math.ceil(0.05 * len(flat_L))))).values.mean()
                G = float(
                    U_bar
                    - lam_dl * max(0.0, float(C_dl) - delta_dl)
                    - eta * max(0.0, (float(cvar95) - deadline) / deadline)
                )
                vals.append(G)

            act = 0 if vals[0] >= vals[1] else 1
            decision_ms = (time.perf_counter() - t0) * 1000.0
            decision_ms_list.append(decision_ms)
            row = sess.step(act)
            pending.append((float(row['finish_s']), act, float(l_est[act]), float(row['latency_s']), deadline))
            rows.append(dict(row, episode=trace_name, method='dynaorch_s32_visual', load=ep['offered_load'], decision_ms=decision_ms))
        sess.env.drain()
    return pd.DataFrame(rows), decision_ms_list


def main():
    torch.set_num_threads(2)
    sec_old = Path('/root/autodl-tmp/dynaorch_section42_8gNW0q')
    outdir = Path('/root/autodl-tmp/dynaorch_section42_v2')
    outdir.mkdir(parents=True, exist_ok=True)

    pairs = json.loads((sec_old / 'visual_profile_pairs.json').read_text())
    fit = [r for r in pairs['train'] if r['profile_group'] == 'fit']
    cal = [r for r in pairs['train'] if r['profile_group'] == 'calibration']
    val_rows = {r['request_id']: r for r in pairs['validation_queue']}
    train_all = fit + cal

    cohort, locked = test_inputs()
    # Verify zero leakage across train / val / test
    train_ids = {r['request_id'] for r in train_all}
    val_ids = set(val_rows)
    test_ids = set(cohort)
    assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids)
    train_imgs = {r['image_sha256'] for r in train_all}
    val_imgs = {r['image_sha256'] for r in val_rows.values()}
    test_imgs = {r['image_sha256'] for r in cohort.values()}
    assert not (train_imgs & val_imgs) and not (train_imgs & test_imgs) and not (val_imgs & test_imgs)

    vdata = torch.load(sec_old / 'visual42_official_replay.pt', weights_only=True)
    val_traces = torch.load(sec_old / 'visual42_official_eval_traces.pt', weights_only=True)
    vdec_val = pd.read_parquet(sec_old / 'visual42_decisions.parquet')
    ref_val = vdec_val[vdec_val['method'] == 'fixed_2b'].reset_index(drop=True)

    X_tr, vec, sc = make_features(train_all)
    y2_tr = np.array([rsvqa_correct(r, '2b') for r in train_all])
    y4_tr = np.array([rsvqa_correct(r, '4b') for r in train_all])

    svc_2b = np.array([r['profiles']['2b']['request_s'] for r in train_all])
    svc_4b = np.array([r['profiles']['4b']['request_s'] for r in train_all])
    fit_iv = torch.cat([ep['arrivals'][:-1].diff().float() for ep in vdata['episodes']['train']]).clamp_min(0.01)
    svc_pool = torch.tensor(np.stack([svc_2b, svc_4b], axis=1), dtype=torch.float32)
    q_pool = torch.tensor(np.stack([y2_tr, y4_tr], axis=1), dtype=torch.float32)

    val_list = list(val_rows.values())
    X_va, _, _ = make_features(val_list, vec, sc)

    print('=== Visual Validation Selection on val_queue (1200 arrivals) ===', flush=True)
    best_c, best_val_s, best_models = None, None, None
    for C in [0.1, 0.25, 0.5, 1.0, 2.0]:
        m2 = LogisticRegression(C=C, max_iter=500).fit(X_tr, y2_tr)
        m4 = LogisticRegression(C=C, max_iter=500).fit(X_tr, y4_tr)
        p2_v = m2.predict_proba(X_va)[:, 1]
        p4_v = m4.predict_proba(X_va)[:, 1]
        q_map_val = {r['request_id']: np.array([p2_v[i], p4_v[i]], dtype=np.float32) for i, r in enumerate(val_list)}
        df_v, _ = run_visual_s32(val_traces, q_map_val, vdata, fit_iv, svc_pool, q_pool)
        sv = summary(df_v, ref_val)
        ac = df_v['action'].value_counts().sort_index().to_dict()
        print(f"  VAL C={C:<4} | ot={sv['on_time_correct_pct']:.2f}% ({sv['on_time_correct_parents']}/1200) | p95={sv['p95_s']:.4f} | cvar={sv['cvar95_s']:.4f} | act={ac}", flush=True)
        if best_val_s is None or (sv['on_time_correct_pct'], -sv['cvar95_s']) > (best_val_s['on_time_correct_pct'], -best_val_s['cvar95_s']):
            best_c, best_val_s, best_models = C, sv, (m2, m4)

    print(f"\nLocked visual C={best_c} (val ot={best_val_s['on_time_correct_pct']:.2f}%)", flush=True)

    # Single frozen evaluation on official TEST cohort (480 arrivals / 80 unique)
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
    test_traces = {
        arm['arm_id']: build_ep([cohort[r['request_id']] for r in rows], rows, meta_2b, prior, arm['nominal_rho'])
        for arm, rows in locked
    }

    test_list = list(cohort.values())
    # Ensure input_bytes is populated from metadata if missing
    for r in test_list:
        if 'input_bytes' not in r:
            r['input_bytes'] = profs[(r['request_id'], '2b')].get('input_bytes', 0)
    X_te, _, _ = make_features(test_list, vec, sc)
    m2, m4 = best_models
    p2_t = m2.predict_proba(X_te)[:, 1]
    p4_t = m4.predict_proba(X_te)[:, 1]
    q_map_test = {r['request_id']: np.array([p2_t[i], p4_t[i]], dtype=np.float32) for i, r in enumerate(test_list)}

    df_test, dms_test = run_visual_s32(test_traces, q_map_test, vdata, fit_iv, svc_pool, q_pool)
    vdec_test = pd.read_parquet(sec_old / 'visual42_test_decisions.parquet')
    ref_test = vdec_test[vdec_test['method'] == 'fixed_2b'].reset_index(drop=True)
    pd.testing.assert_frame_equal(df_test[KEYS], ref_test[KEYS], check_dtype=False, rtol=0, atol=0)
    s_test = summary(df_test, ref_test)
    df_test.to_parquet(outdir / 'dynaorch_s32_visual_test.parquet', index=False)

    print(f"TEST DynaOrch S3.2 Visual | ot={s_test['on_time_correct_pct']:.2f}% ({s_test['on_time_correct_parents']}/480) | st={s_test['strict_correct_pct']:.2f}% | p95={s_test['p95_s']:.6f} | cvar={s_test['cvar95_s']:.6f} | mean_ms={np.mean(dms_test):.2f} | act={df_test['action'].value_counts().sort_index().to_dict()}")

    # Per question_type breakdown on TEST
    qt_map = {k: v['question_type'] for k, v in cohort.items()}
    df_test['qtype'] = df_test['request_id'].map(qt_map)
    print('TEST breakdown by question_type:')
    print(df_test.groupby(['qtype', 'action']).agg(n=('quality', 'count'), acc=('quality', 'mean')).to_string())

    (outdir / 'visual_s32_metadata.json').write_text(json.dumps(dict(
        selected_C=best_c,
        val_summary=best_val_s,
        test_summary=s_test,
        mean_decision_ms=float(np.mean(dms_test)),
        p95_decision_ms=float(np.quantile(dms_test, 0.95)),
    ), indent=2, default=float))


if __name__ == '__main__':
    main()
