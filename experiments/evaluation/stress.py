#!/usr/bin/env python3
"""
Real Replay R1: Tight-SLO Stress Ablation on the Disjoint Check Cohort (n=413).
Uses the exact MultiNodeSession, frozen RSSM world model, GRPO proposer, and
real profiled Qwen3 BF16 latencies/outcomes from full_dispatch_inputs_20261028.pt.

Tests continuous causal dual-penalty & residual adaptation across episodes under
tight-SLO stress (deadline_s=10.0s and 12.0s, delta_dl in {0.20, 0.15, 0.10}),
with eta_lam calibrated strictly on FIT and locked on disjoint CHECK.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.multinode.session import MultiNodeSession

from matched_text import summary
from online_lp_adapted import fit_quality
from run_text_dynaorch_s32 import compute_fit_calibration, _fit_grpo_direct, score_candidates_s32


KEYS = ['episode', 'step', 'dataset', 'request_id', 'arrival_s', 'deadline_s']


def run_continuous_stress(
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
    delta_dl: float,
    eta_lam: float,
    eta: float | None = None,
    enable_probe: bool = True,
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
    probes_done = 0
    lat_errs = []
    dl_viols = []

    # Carry causal online state (residual bias & dual penalty) across episodes
    bias_lat = calib['rssm_b0'].clone()
    lam_dl = float(cfg['lam0'])

    for ep_id, ep in enumerate(data['episodes']['train']):
        # Override episode deadline in context[:, 9] to evaluate tight-SLO regimes
        ep_mod = dict(ep)
        ctx_mod = ep['context'].clone()
        ctx_mod[:, 9] = float(deadline_override)
        ep_mod['context'] = ctx_mod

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

            sess.begin_decision(enable_probe=enable_probe)
            if t in sess.env.probed:
                probes_done += 1
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            est = sess.env.estimates()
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
                est_act = est.get((node_of[act], reg_of[act]), float(l_raw[act]))
                pred_lat_chosen = float(
                    (1.0 - cfg['s_rssm_w']) * est_act
                    + cfg['s_rssm_w'] * (float(l_raw[act]) + float(bias_lat[act]))
                )
            else:
                act = 4
                l_raw = torch.zeros(4)
                pred_lat_chosen = 0.0

            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                lat_errs.append(abs(float(row['latency_s']) - pred_lat_chosen))
                dl_viols.append(1.0 if float(row['latency_s']) > deadline else 0.0)
                pending.append((float(row['finish_s']), act, float(l_raw[act]), float(row['latency_s']), deadline))
            rows.append(dict(row, episode=ep_id))
        sess.env.drain()

        # Flush remaining episode completions causally into online feedback
        for fin_s, a_old, pl, ol, dl_old in sorted(pending):
            bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
            if update_penalty:
                lam_dl = max(0.0, min(4.0, lam_dl + cfg['eta_lam'] * ((1.0 if ol > dl_old else 0.0) - cfg['delta_dl'])))

    df = pd.DataFrame(rows)
    s = summary(df, df)
    return dict(
        variant=name,
        deadline_s=deadline_override,
        delta_dl=delta_dl,
        eta_lam=eta_lam,
        parents=int(s['parents']),
        on_time_correct_pct=round(float(s['on_time_correct_pct']), 4),
        strict_correct_pct=round(float(s['strict_correct_pct']), 4),
        dv_pct=round(100.0 * float(np.mean(dl_viols)), 4),
        p95_s=round(float(s['p95_s']), 4),
        cvar95_s=round(float(s['cvar95_s']), 4),
        final_lam=round(float(lam_dl), 4),
        probes_executed=int(probes_done),
    )


def main():
    torch.set_num_threads(2)
    sec_v2 = Path('/root/autodl-tmp/dynaorch_section42_v2')
    outdir = Path(__file__).resolve().parent / 'stress'
    outdir.mkdir(parents=True, exist_ok=True)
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
    bundle, fit, check, _, _ = load('/root/autodl-tmp/WMSched-LLM', args.inputs, 'cpu')
    pred_bundle = ctx['restored']['predictor']
    normalizer = ctx['restored']['normalizer']
    indices = sorted({i for n in fit['nodes'] for i in n['instances']})
    node_of = [a['node_index'] for a in fit['actions'][:4]]
    reg_of = [a['registry_index'] for a in fit['actions'][:4]]

    calib = compute_fit_calibration(fit, pred_bundle, indices, node_of, reg_of)
    actor = _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, base_cfg)

    # 1. Calibrate eta_lam strictly on FIT at D=10s, delta_dl=0.15
    print('=== CALIBRATING eta_lam ON FIT (n=1215, D=10s, delta_dl=0.15) ===')
    for el in [0.03, 0.15, 0.35]:
        r_fit = run_continuous_stress('FIT-Full', fit, pred_bundle, normalizer, calib, actor, base_cfg, node_of, reg_of, deadline_override=10.0, delta_dl=0.15, eta_lam=el)
        print(r_fit)

    # 2. Locked check evaluation across D=10s and delta_dl in {0.20, 0.15, 0.10}
    print('=== LOCKED CHECK EVALUATION (n=413) ===')
    rows = []
    for dl_s in [12.0, 10.0]:
        for ddl in [0.20, 0.15, 0.10]:
            for vname, kw in [
                ('DynaOrch-Full', dict(eta_lam=0.35, update_penalty=True, enable_probe=True)),
                ('DynaOrch-FixedPenalty', dict(eta_lam=0.0, update_penalty=False, enable_probe=True)),
                ('DynaOrch-NoCVaR', dict(eta_lam=0.35, eta=0.0, update_penalty=True, enable_probe=True)),
                ('DynaOrch-NoProbe', dict(eta_lam=0.35, update_penalty=True, enable_probe=False)),
            ]:
                r = run_continuous_stress(vname, check, pred_bundle, normalizer, calib, actor, base_cfg, node_of, reg_of, deadline_override=dl_s, delta_dl=ddl, **kw)
                rows.append(r)
                print(r)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(outdir / 'real_s1_tight_slo.csv', index=False)
    (outdir / 'real_s1_tight_slo.json').write_text(json.dumps(rows, indent=2))
    print('SAVED real_s1_tight_slo.csv/json')


if __name__ == '__main__':
    main()
