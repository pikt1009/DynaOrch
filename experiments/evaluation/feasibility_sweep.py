#!/usr/bin/env python3
"""
Experiment A: SLO Feasibility Frontier & CVaR Tail-Risk Protection
Runs on the disjoint check cohort (n=413) across deadlines D in {10, 12, 15, 20} s
with violation budget delta_dl = 0.20, comparing:
  - DynaOrch-Full (RSSM + CVaR + causal dual update, locked eta_lam=0.35 for tight SLOs / 0.03 for nominal)
  - DynaOrch-NoCVaR (eta=0)
  - DynaOrch-FixedPenalty (eta_lam=0)
  - Analytic queue-aware (exact paper_controls.py definition)
Reports pooled and per-offered-load (rho in {0.6, 0.9, 1.2}) metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.multinode.session import MultiNodeSession

from matched_text import summary, target
from online_lp_adapted import fit_quality
from run_text_dynaorch_s32 import compute_fit_calibration, _fit_grpo_direct, score_candidates_s32


def eval_rows(rows: list[dict], deadline_s: float, w_L: float = 0.03) -> dict:
    df = pd.DataFrame(rows)
    n = len(df)
    lat = df['latency_s'].to_numpy(dtype=float)
    q = df['quality'].to_numpy(dtype=float)
    ot_ok = ((q >= 0.5) & (lat <= deadline_s)).astype(float)
    st_ok = (q >= 0.5).astype(float)
    dv = (lat > deadline_s).astype(float)
    k_tail = max(1, int(np.ceil(0.05 * n)))
    cvar95 = float(np.sort(lat)[-k_tail:].mean())
    p95 = float(np.quantile(lat, 0.95, method='nearest'))
    util = float(np.mean(q - w_L * lat / deadline_s))
    util_strict = float(np.mean(ot_ok - w_L * lat / deadline_s))
    return dict(
        n=int(n),
        ot_pct=round(100.0 * float(ot_ok.mean()), 4),
        st_pct=round(100.0 * float(st_ok.mean()), 4),
        dv_pct=round(100.0 * float(dv.mean()), 4),
        mean_lat_s=round(float(lat.mean()), 4),
        p95_s=round(p95, 4),
        cvar95_s=round(cvar95, 4),
        utility=round(util, 4),
        utility_strict=round(util_strict, 4),
    )


def run_dynaorch(
    name: str,
    data: dict,
    pred_bundle,
    normalizer,
    calib: dict,
    actor,
    base_cfg: dict,
    node_of: list[int],
    reg_of: list[int],
    *,
    deadline_override: float,
    delta_dl: float = 0.20,
    eta_lam: float = 0.35,
    eta: float | None = None,
    update_penalty: bool = True,
    seed: int = 2026,
):
    cfg = dict(base_cfg)
    cfg['delta_dl'] = float(delta_dl)
    cfg['eta_lam'] = float(eta_lam)
    if eta is not None:
        cfg['eta'] = float(eta)
    count = len(data['actions'])
    rows = []
    bias_lat = calib['rssm_b0'].clone()
    lam_dl = float(cfg['lam0'])

    for ep_id, ep in enumerate(data['episodes']['train']):
        ep_mod = dict(ep)
        ctx_mod = ep['context'].clone()
        ctx_mod[:, 9] = float(deadline_override)
        ep_mod['context'] = ctx_mod
        rho = float(ep.get('offered_load', -1.0))

        sess = MultiNodeSession(ep_mod, data['catalog'], data['nodes'], data['config'])
        pred = pred_bundle.fork()
        gen = torch.Generator().manual_seed(seed + ep_id)
        pending = []

        while not sess.env.done:
            t = sess.env.cursor
            now_s = float(ep_mod['arrivals'][t])
            still, viols = [], []
            for fin_s, a_old, pl, ol, dl_old in pending:
                if fin_s <= now_s:
                    bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
                    viols.append(1.0 if ol > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pl, ol, dl_old))
            pending = still
            if viols and update_penalty:
                lam_dl = max(0.0, min(4.0, lam_dl + cfg['eta_lam'] * (sum(viols) / len(viols) - cfg['delta_dl'])))

            sess.begin_decision(enable_probe=True)
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            deadline = float(ep_mod['context'][t, 9])

            if len(legal) > 3:
                feat = policy_features(sess.state(), f, normalizer, method='rssm').reshape(1, -1)
                m_vec = torch.zeros(1, count, dtype=torch.float32)
                for a in legal:
                    m_vec[0, a] = 1.0
                with torch.no_grad():
                    top_idx, _ = actor.select_top_k(feat, m_vec, k=3)
                cand = [int(a) for a in top_idx[0].tolist() if int(a) in legal]
            else:
                cand = legal

            if cand:
                scores, l_raw = score_candidates_s32(
                    sess, f, cand, deadline, bias_lat, lam_dl, calib, node_of, reg_of, gen,
                    H=cfg['H'], N=cfg['N'], w_L=cfg['w_L'], q_bonus=cfg['q_bonus'],
                    eta=cfg['eta'], delta_dl=cfg['delta_dl'], future_w=cfg['future_w'],
                    s_rssm_w=cfg['s_rssm_w'], temp_ot=cfg['temp_ot'],
                    l_tail_mult=cfg['l_tail_mult'], res_scale=cfg['res_scale'],
                )
                act = int(cand[int(scores[cand].argmax())])
            else:
                act = 4
                l_raw = torch.zeros(4)

            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                pending.append((float(row['finish_s']), act, float(l_raw[act]), float(row['latency_s']), deadline))
            rows.append(dict(row, episode=ep_id, rho=rho))
        sess.env.drain()
        for fin_s, a_old, pl, ol, dl_old in sorted(pending):
            bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
            if update_penalty:
                lam_dl = max(0.0, min(4.0, lam_dl + cfg['eta_lam'] * ((1.0 if ol > dl_old else 0.0) - cfg['delta_dl'])))

    out = []
    m_all = eval_rows(rows, deadline_override, w_L=cfg['w_L'])
    out.append(dict(variant=name, deadline_s=deadline_override, delta_dl=delta_dl, rho='all', final_lam=round(float(lam_dl), 4), **m_all))
    for rv in sorted({r['rho'] for r in rows}):
        sub = [r for r in rows if r['rho'] == rv]
        out.append(dict(variant=name, deadline_s=deadline_override, delta_dl=delta_dl, rho=f'{rv:.1f}', final_lam=round(float(lam_dl), 4), **eval_rows(sub, deadline_override, w_L=cfg['w_L'])))
    return out


def run_analytic(data: dict, regressions, indices, deadline_override: float, delta_dl: float = 0.20, w_L: float = 0.03):
    rows = []
    for ep_id, ep in enumerate(data['episodes']['train']):
        ep_mod = dict(ep)
        ctx_mod = ep['context'].clone()
        ctx_mod[:, 9] = float(deadline_override)
        ep_mod['context'] = ctx_mod
        rho = float(ep.get('offered_load', -1.0))

        sess = MultiNodeSession(ep_mod, data['catalog'], data['nodes'], data['config'])
        while not sess.env.done:
            sess.begin_decision(enable_probe=False)
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            if legal:
                context = sess.env.episode['context'][sess.env.cursor]
                deadline = float(context[9])
                ds = sess.env.episode['datasets'][sess.env.cursor]
                mean, scale, weights, offset = regressions[ds]
                probs = expit(np.r_[1, (context[7:9].numpy() - mean) / scale] @ weights + offset)
                est = sess.env.estimates()
                def rank(a):
                    node, index = target(sess, a)
                    eta_s = est[node, index]
                    q_p = probs[indices.index(index)]
                    ot_p = expit((deadline - eta_s) / max(0.5, 0.1 * deadline))
                    return q_p * ot_p, -eta_s, -a
                act = max(legal, key=rank)
            else:
                act = 4
            row = sess.step(act)
            rows.append(dict(row, episode=ep_id, rho=rho))
        sess.env.drain()

    out = []
    out.append(dict(variant='Analytic', deadline_s=deadline_override, delta_dl=delta_dl, rho='all', final_lam=np.nan, **eval_rows(rows, deadline_override, w_L=w_L)))
    for rv in sorted({r['rho'] for r in rows}):
        sub = [r for r in rows if r['rho'] == rv]
        out.append(dict(variant='Analytic', deadline_s=deadline_override, delta_dl=delta_dl, rho=f'{rv:.1f}', final_lam=np.nan, **eval_rows(sub, deadline_override, w_L=w_L)))
    return out


def main():
    torch.set_num_threads(2)
    sec_v2 = Path('/root/autodl-tmp/dynaorch_section42_v2')
    outdir = Path(__file__).resolve().parent
    meta = json.loads((sec_v2 / 'text_s32_metadata.json').read_text())
    base_cfg = meta['selected_config']

    model_dir = Path('/root/autodl-tmp/WMSched-LLM/artifacts/multinode')
    init_dir = model_dir / 'dispatch_grpo_init_20261028'
    ckpt = Path('/root/autodl-tmp/WMSched-LLM/runs/routing/dispatch_multiseed_cuda_20261028_135628_1582/jobs/exact_seed2026/attempt_001/best.pt')
    args = argparse.Namespace(
        root='/root/autodl-tmp/WMSched-LLM',
        inputs=str(model_dir / 'full_dispatch_inputs_20261028.pt'),
        components=str(init_dir / 'fit_components.pt'),
        warmstart=str(init_dir / 'warmstart.pt'),
        checkpoint=str(ckpt),
        device='cpu',
    )
    ctx = frozen_context(args)
    _, fit, check, _, _ = load('/root/autodl-tmp/WMSched-LLM', args.inputs, 'cpu')
    pred_bundle = ctx['restored']['predictor']
    normalizer = ctx['restored']['normalizer']
    indices = sorted({i for n in fit['nodes'] for i in n['instances']})
    node_of = [a['node_index'] for a in fit['actions'][:4]]
    reg_of = [a['registry_index'] for a in fit['actions'][:4]]

    calib = compute_fit_calibration(fit, pred_bundle, indices, node_of, reg_of)
    actor = _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, base_cfg)
    regressions = fit_quality(fit, indices)

    all_rows = []
    for dl_s in [10.0, 12.0, 15.0, 20.0]:
        eta_l = 0.35 if dl_s <= 12.0 else base_cfg['eta_lam']
        print(f'=== D={dl_s}s (eta_lam={eta_l}) ===', flush=True)
        for vname, kw in [
            ('DynaOrch-Full', dict(eta_lam=eta_l, update_penalty=True)),
            ('DynaOrch-NoCVaR', dict(eta_lam=eta_l, eta=0.0, update_penalty=True)),
            ('DynaOrch-FixedPenalty', dict(eta_lam=0.0, update_penalty=False)),
        ]:
            rs = run_dynaorch(vname, check, pred_bundle, normalizer, calib, actor, base_cfg, node_of, reg_of, deadline_override=dl_s, delta_dl=0.20, **kw)
            all_rows.extend(rs)
            print(' ', rs[0], flush=True)
        ra = run_analytic(check, regressions, indices, deadline_override=dl_s, delta_dl=0.20, w_L=base_cfg['w_L'])
        all_rows.extend(ra)
        print(' ', ra[0], flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(outdir / 'feasibility_sweep.csv', index=False)
    (outdir / 'feasibility_sweep.json').write_text(json.dumps(all_rows, indent=2))
    print('DONE FEASIBILITY SWEEP:', len(df), 'rows')


if __name__ == '__main__':
    main()
