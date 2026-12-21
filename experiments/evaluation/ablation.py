"""
Section 4.3 Fast-Path Ablation Study on the Disjoint Check Cohort (n=413, D=15s).
Strictly aligned with Section 4.2 DynaOrch fast path (cfg_05_est_rssm, K=3, H=4, N=32).
Zero data leakage: all models, residuals, priors, and GRPO proposer come strictly from FIT.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.multinode.session import MultiNodeSession

from matched_text import summary
from online_lp_adapted import fit_quality
from run_text_dynaorch_s32 import compute_fit_calibration, _fit_grpo_direct, score_candidates_s32


KEYS = ['episode', 'step', 'dataset', 'request_id', 'arrival_s', 'deadline_s']


def run_variant(
    name: str,
    control_name: str | None,
    data: dict,
    pred_bundle,
    normalizer,
    calib: dict,
    actor,
    regs_fit: dict,
    fit_dp_prior: torch.Tensor,
    fit_sem_mean: torch.Tensor,
    base_cfg: dict,
    ref_chk: pd.DataFrame,
    node_of: list[int],
    reg_of: list[int],
    *,
    H: int | None = None,
    eta: float | None = None,
    enable_probe: bool = True,
    proposer_mode: str = 'grpo',
    K: int = 3,
    use_residual: bool = True,
    update_penalty: bool = True,
    analytic_predictor: bool = False,
    use_prior_diff: bool = False,
    seed: int = 2026,
):
    cfg = dict(base_cfg)
    if H is not None:
        cfg['H'] = H
    if eta is not None:
        cfg['eta'] = eta

    # Prepare predictor & episodes for DirectPrior vs standard
    if use_prior_diff:
        pred_use = copy.copy(pred_bundle)
        pred_use.semantic_bank = dict(
            pred_bundle.semantic_bank,
            embeddings=fit_sem_mean.expand_as(pred_bundle.semantic_bank['embeddings']).clone(),
        )
        episodes = [
            dict(
                ep,
                context=torch.cat(
                    [ep['context'][:, :12], fit_dp_prior[None, :].expand(len(ep['context']), -1)],
                    dim=1,
                ),
            )
            for ep in data['episodes']['train']
        ]
    else:
        pred_use = pred_bundle
        episodes = data['episodes']['train']

    count = len(data['actions'])
    rows = []
    dms_list = []
    probes_done = 0
    lat_errs = []
    dl_viols = []

    for ep_id, ep in enumerate(episodes):
        sess = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        pred = pred_use.fork()
        gen = torch.Generator().manual_seed(seed + ep_id)
        bias_lat = torch.zeros(4) if (not use_residual or analytic_predictor) else calib['rssm_b0'].clone()
        lam_dl = float(cfg['lam0'])
        pending = []

        while not sess.env.done:
            t0 = time.perf_counter()
            t = sess.env.cursor
            now_s = float(ep['arrivals'][t])

            still, viols = [], []
            for fin_s, a_old, pl, ol, dl_old in pending:
                if fin_s <= now_s:
                    if use_residual:
                        bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
                    viols.append(1.0 if ol > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pl, ol, dl_old))
            pending = still
            if viols and update_penalty:
                lam_dl = max(0.0, min(2.0, lam_dl + cfg['eta_lam'] * (sum(viols) / len(viols) - cfg['delta_dl'])))

            sess.begin_decision(enable_probe=enable_probe)
            if t in sess.env.probed:
                probes_done += 1
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            est = sess.env.estimates()
            deadline = float(ep['context'][t, 9])

            if proposer_mode == 'grpo' and len(legal) > K:
                feat = policy_features(sess.state(), f, normalizer, method='rssm').reshape(1, -1)
                m_vec = torch.zeros(1, count, dtype=torch.float32)
                for a in legal:
                    m_vec[0, a] = 1.0
                with torch.no_grad():
                    top_idx, _ = actor.select_top_k(feat, m_vec, k=K)
                cand = [int(a) for a in top_idx[0].tolist() if int(a) in legal]
            elif proposer_mode == 'heuristic' and len(legal) > K:
                cand = sorted(legal, key=lambda a: (est.get((node_of[a], reg_of[a]), 1e9), a))[:K]
            else:
                cand = legal

            if analytic_predictor:
                task = ep['datasets'][t]
                mean, scale, weights, offset = regs_fit[task]
                q_ana = expit(np.r_[1, (ep['context'][t, 7:9].numpy() - mean) / scale] @ weights + offset)
                l_ana = [est.get((node_of[a], reg_of[a]), float(f['latency_s'][a])) for a in range(4)]
                f_use = {
                    'quality_prob': torch.tensor(list(q_ana) + [0.0], dtype=torch.float32),
                    'latency_s': torch.tensor(l_ana + [0.0], dtype=torch.float32),
                }
                cfg_use = dict(cfg, s_rssm_w=0.0)
            else:
                f_use = f
                cfg_use = cfg

            if cand:
                scores, l_raw = score_candidates_s32(
                    sess, f_use, cand, deadline, bias_lat, lam_dl, calib, node_of, reg_of, gen,
                    H=cfg_use['H'], N=cfg_use['N'], w_L=cfg_use['w_L'], q_bonus=cfg_use['q_bonus'],
                    eta=cfg_use['eta'], delta_dl=cfg_use['delta_dl'], future_w=cfg_use['future_w'],
                    s_rssm_w=cfg_use['s_rssm_w'], temp_ot=cfg_use['temp_ot'],
                    l_tail_mult=cfg_use['l_tail_mult'], res_scale=cfg_use['res_scale'],
                )
                act = int(cand[int(scores[cand].argmax())])
                est_act = est.get((node_of[act], reg_of[act]), float(l_raw[act]))
                pred_lat_chosen = float(
                    (1.0 - cfg_use['s_rssm_w']) * est_act
                    + cfg_use['s_rssm_w'] * (float(l_raw[act]) + float(bias_lat[act]))
                )
            else:
                act = 4
                l_raw = torch.zeros(4)
                pred_lat_chosen = 0.0

            dms = (time.perf_counter() - t0) * 1000.0
            dms_list.append(dms)
            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                lat_errs.append(abs(float(row['latency_s']) - pred_lat_chosen))
                dl_viols.append(1.0 if float(row['latency_s']) > deadline else 0.0)
                pending.append((float(row['finish_s']), act, float(l_raw[act]), float(row['latency_s']), deadline))
            rows.append(dict(row, episode=ep_id, decision_ms=dms))
        sess.env.drain()

    df = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(df[KEYS], ref_chk[KEYS], check_dtype=False, rtol=0, atol=0)
    s = summary(df, ref_chk)
    return df, dict(
        variant=name,
        control=control_name or 'N/A',
        parents=int(s['parents']),
        unique_requests=int(df['request_id'].nunique()),
        on_time_correct_parents=int(s['on_time_correct_parents']),
        strict_correct_parents=int(s['correct_parents']),
        on_time_correct_pct=float(s['on_time_correct_pct']),
        strict_correct_pct=float(s['strict_correct_pct']),
        p95_s=float(s['p95_s']),
        cvar95_s=float(s['cvar95_s']),
        deadline_violation_pct=round(100.0 * float(np.mean(dl_viols)), 6),
        latency_mae_s=round(float(np.mean(lat_errs)), 6),
        mean_decision_ms=round(float(np.mean(dms_list)), 4),
        p95_decision_ms=round(float(np.quantile(dms_list, 0.95)), 4),
        probes_executed=int(probes_done),
    )


def main():
    torch.set_num_threads(2)
    sec_old = Path('/root/autodl-tmp/dynaorch_section42_8gNW0q')
    sec_v2 = Path('/root/autodl-tmp/dynaorch_section42_v2')
    outdir = Path(__file__).resolve().parent / 'ablation'
    outdir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((sec_v2 / 'text_s32_metadata.json').read_text())
    base_cfg = meta['selected_config']

    model_dir = Path('artifacts/multinode')
    init_dir = model_dir / 'dispatch_grpo_init_20261028'
    ckpt = Path('runs/routing/dispatch_multiseed_cuda_20261028_135628_1582/jobs/exact_seed2026/attempt_001/best.pt')
    args = argparse.Namespace(
        root='.',
        inputs=str(model_dir / 'full_dispatch_inputs_20261028.pt'),
        components=str(init_dir / 'fit_components.pt'),
        warmstart=str(init_dir / 'warmstart.pt'),
        checkpoint=str(ckpt),
        device='cpu',
    )
    ctx = frozen_context(args)
    bundle, fit, check, _, _ = load('.', args.inputs, 'cpu')
    assert not (set(map(tuple, bundle['fit_keys'])) & set(map(tuple, bundle['check_keys'])))

    pred_bundle = ctx['restored']['predictor']
    normalizer = ctx['restored']['normalizer']
    indices = sorted({i for n in fit['nodes'] for i in n['instances']})
    node_of = [a['node_index'] for a in fit['actions'][:4]]
    reg_of = [a['registry_index'] for a in fit['actions'][:4]]

    calib = compute_fit_calibration(fit, pred_bundle, indices, node_of, reg_of)
    actor = _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, base_cfg)
    regs_fit = fit_quality(fit, indices)
    ref_chk = pd.read_parquet(sec_old / 'analytic_quality_queue.parquet')

    fit_dp_prior = torch.cat([ep['context'][:, 12:17] for ep in fit['episodes']['train']]).mean(0)
    fit_sem_rows = [pred_bundle.semantic_index[k] for k in map(tuple, bundle['fit_keys']) if k in pred_bundle.semantic_index]
    fit_sem_mean = pred_bundle.semantic_bank['embeddings'][fit_sem_rows].mean(0, keepdim=True)

    # 1-episode warm-up pass before timing
    warm_data = dict(check, episodes=dict(train=check['episodes']['train'][:2]))
    _ = run_variant(
        'Warmup', None, warm_data, pred_bundle, normalizer, calib, actor,
        regs_fit, fit_dp_prior, fit_sem_mean, base_cfg,
        ref_chk[ref_chk['episode'] < 2].reset_index(drop=True), node_of, reg_of,
    )

    specs = [
        ('DynaOrch-Full',          None,              dict(enable_probe=True)),
        ('DynaOrch-Analytic',      'DynaOrch-Full',   dict(enable_probe=True, analytic_predictor=True)),
        ('DynaOrch-H1',            'DynaOrch-Full',   dict(enable_probe=True, H=1)),
        ('DynaOrch-NoCVaR',        'DynaOrch-Full',   dict(enable_probe=True, eta=0.0)),
        ('DynaOrch-NoProbe',       'DynaOrch-Full',   dict(enable_probe=False)),
        ('DynaOrch-HeuristicTopK', 'DynaOrch-Full',   dict(enable_probe=True, proposer_mode='heuristic', K=3)),
        ('DynaOrch-AllCandidates', 'DynaOrch-Full',   dict(enable_probe=True, proposer_mode='all', K=4)),
        ('DynaOrch-NoResidual',    'DynaOrch-Full',   dict(enable_probe=True, use_residual=False)),
        ('DynaOrch-FixedPenalty',  'DynaOrch-Full',   dict(enable_probe=True, update_penalty=False)),
        ('DynaOrch-Direct',        None,              dict(enable_probe=False, use_prior_diff=False)),
        ('DynaOrch-DirectPrior',   'DynaOrch-Direct', dict(enable_probe=False, use_prior_diff=True)),
    ]

    records = {}
    ordered_rows = []
    for vname, ctrl, kw in specs:
        df_v, rec = run_variant(
            vname, ctrl, check, pred_bundle, normalizer, calib, actor,
            regs_fit, fit_dp_prior, fit_sem_mean, base_cfg, ref_chk, node_of, reg_of, **kw
        )
        slug = vname.lower().replace('-', '_')
        df_v.to_parquet(outdir / f'{slug}.parquet', index=False)
        records[vname] = rec
        ordered_rows.append(rec)

    # Compute paired delta (pp) relative to each variant's control
    for rec in ordered_rows:
        if rec['control'] == 'N/A':
            rec['delta_pp'] = None
        else:
            rec['delta_pp'] = round(rec['on_time_correct_pct'] - records[rec['control']]['on_time_correct_pct'], 6)

    # Assert DynaOrch-Full matches Section 4.2 DynaOrch fast path
    full = records['DynaOrch-Full']
    assert abs(full['on_time_correct_pct'] - 74.33414) < 1e-4, full
    assert abs(full['p95_s'] - 20.754537) < 1e-4, full
    assert abs(full['cvar95_s'] - 24.132884) < 1e-4, full

    df_out = pd.DataFrame(ordered_rows)
    cols = [
        'variant', 'control', 'parents', 'unique_requests', 'on_time_correct_parents',
        'strict_correct_parents', 'on_time_correct_pct', 'delta_pp', 'strict_correct_pct',
        'p95_s', 'cvar95_s', 'deadline_violation_pct', 'latency_mae_s',
        'mean_decision_ms', 'p95_decision_ms', 'probes_executed',
    ]
    df_out = df_out[cols]
    df_out.to_csv(outdir / 'DynaOrch_4_3_Table2_Ablation.csv', index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
    (outdir / 'ablation_summary.json').write_text(json.dumps(ordered_rows, indent=2))
    print(df_out[['variant', 'on_time_correct_pct', 'delta_pp', 'p95_s', 'cvar95_s', 'mean_decision_ms', 'latency_mae_s', 'deadline_violation_pct', 'probes_executed']].to_string(index=False))


if __name__ == '__main__':
    main()
