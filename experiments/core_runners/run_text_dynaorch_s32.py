"""
Section 3.2 DynaOrch Fast-Path Controller (Text + GSM8K Decomposition Subset)
Strictly zero-leakage:
  - Calibration of initial RSSM service-time bias, centered service residuals,
    empirical workload pool, GRPO top-K proposer, and hyperparameter selection
    are performed ONLY on `fit` (128 episodes, 1215 requests).
  - Locked configuration is evaluated once on `check` (413 requests) and
    the matched GSM8K decomposition cohort (344 requests).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmsched_llm.multinode.alignment import filter_episode
from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.multinode.session import MultiNodeSession
from wmsched_llm.routing.grpo import GRPORouter
from wmsched_llm.routing.service_time import estimate_service_s

from matched_text import run_replay, summary
from online_lp_adapted import OnlineLP, fit_quality
from paper_controls import queue_aware


KEYS = ['episode', 'step', 'dataset', 'request_id', 'arrival_s', 'deadline_s']


def compute_fit_calibration(fit, pred_bundle, indices, node_of, reg_of):
    """Calibrate initial RSSM bias, pure zero-mean service residuals, and empirical future pool strictly on FIT."""
    svc_mult = np.array([fit['nodes'][n]['service_multiplier'] for n in node_of], dtype=np.float32)
    rssm_bias_samples = [[] for _ in range(4)]
    est_res_samples = [[] for _ in range(4)]

    # Single causal pass over FIT using Analytic action schedule so queue states are realistic
    regs_fit = fit_quality(fit, indices)
    ana_choose = queue_aware(regs_fit, indices)

    for ep in fit['episodes']['train']:
        sess = MultiNodeSession(ep, fit['catalog'], fit['nodes'], fit['config'])
        pred = pred_bundle.fork()
        while not sess.env.done:
            t = sess.env.cursor
            sess.begin_decision(enable_probe=False)
            allowed = sess.mask()
            candidates = [i for i, ok in enumerate(allowed) if ok]
            f = pred.predict(sess)
            est = sess.env.estimates()
            sv = estimate_service_s(ep['context'][t], fit['catalog'])

            for a in range(4):
                if allowed[a]:
                    w = float(sess.env.node_state(node_of[a])[1])
                    act_svc = float(ep['inference_s'][t, reg_of[a]]) * float(svc_mult[a])
                    rssm_svc = float(f['latency_s'][a]) - w
                    est_svc = float(sv[reg_of[a]]) * float(svc_mult[a])
                    rssm_bias_samples[a].append(act_svc - rssm_svc)
                    est_res_samples[a].append(act_svc - est_svc)

            if sess.actions[candidates[0]]['kind'] == 'reject':
                act = candidates[0]
            else:
                key = (ep['datasets'][t], ep['request_ids'][t])
                act = ana_choose(sess, candidates, key)
            sess.step(act)
            pred.commit(act, sess.feedback())
        sess.env.drain()

    rssm_b0 = torch.tensor([float(np.mean(rssm_bias_samples[a])) for a in range(4)], dtype=torch.float32)
    est_b0 = torch.tensor([float(np.mean(est_res_samples[a])) for a in range(4)], dtype=torch.float32)
    # Pure zero-mean service residuals for RSSM and Est
    rssm_res = {
        a: torch.tensor(sorted([v - float(rssm_b0[a]) for v in rssm_bias_samples[a]]), dtype=torch.float32)
        for a in range(4)
    }
    est_res = {
        a: torch.tensor(sorted([v - float(est_b0[a]) for v in est_res_samples[a]]), dtype=torch.float32)
        for a in range(4)
    }

    # Empirical workload pool strictly from FIT
    fit_intervals = torch.cat(
        [ep['arrivals'][:-1].diff().float() for ep in fit['episodes']['train'] if len(ep['arrivals']) > 2]
    ).clamp_min(0.1)

    req_pool = {}
    for ep in fit['episodes']['train']:
        for t, (ds, rid) in enumerate(zip(ep['datasets'], ep['request_ids'])):
            if (ds, rid) not in req_pool:
                req_pool[(ds, rid)] = (
                    ep['quality'][t, indices].ge(1 - 1e-9).float(),
                    ep['inference_s'][t, indices].float() * torch.tensor(svc_mult, dtype=torch.float32),
                )
    fit_q_pool = torch.stack([v[0] for v in req_pool.values()])
    fit_svc_pool = torch.stack([v[1] for v in req_pool.values()])

    return dict(
        rssm_b0=rssm_b0,
        est_b0=est_b0,
        rssm_res=rssm_res,
        est_res=est_res,
        fit_intervals=fit_intervals,
        fit_q_pool=fit_q_pool,
        fit_svc_pool=fit_svc_pool,
    )


def score_candidates_s32(
    sess,
    forecast,
    legal,
    deadline: float,
    bias_lat: torch.Tensor,
    lam_dl: float,
    calib: dict,
    node_of: list[int],
    reg_of: list[int],
    gen: torch.Generator,
    *,
    H: int,
    N: int,
    w_L: float,
    q_bonus: float,
    eta: float,
    delta_dl: float,
    future_w: float,
    s_rssm_w: float,
    temp_ot: float,
    l_tail_mult: float,
    res_scale: float,
):
    """Evaluate legal candidates via Section 3.2 shared-workload rollout + CVaR objective (Eqs. 12-15)."""
    ep = sess.env.episode
    t = sess.env.cursor
    est = sess.env.estimates()

    q_hat = forecast['quality_prob'][:4].clamp(0.0, 1.0)
    w0 = float(sess.env.node_state(0)[1])
    w1 = float(sess.env.node_state(1)[1])
    waits = torch.tensor([w0, w0, w0, w1], dtype=torch.float32)

    l_rssm = forecast['latency_s'][:4].clamp_min(0.05)
    l_est = torch.tensor(
        [est.get((node_of[a], reg_of[a]), float(l_rssm[a])) for a in range(4)],
        dtype=torch.float32,
    )
    l_rssm_corr = (l_rssm + bias_lat).clamp_min(0.05)
    l_hat = ((1.0 - s_rssm_w) * l_est + s_rssm_w * l_rssm_corr).clamp_min(0.05)

    base_work = torch.tensor([w0, w1], dtype=torch.float32).repeat(N, 1)
    if H > 1:
        hist_iv = (
            ep['arrivals'][max(0, t - 8): t + 1].diff().float().clamp_min(0.1)
            if t > 0
            else calib['fit_intervals']
        )
        dt = hist_iv[torch.randint(len(hist_iv), (N, H - 1), generator=gen)]
        spans = dt.cumsum(1)
        svc_idx = torch.randint(len(calib['fit_svc_pool']), (N, H - 1), generator=gen)
        fut_svc = calib['fit_svc_pool'][svc_idx]
        fut_q = calib['fit_q_pool'][svc_idx]

    u_quant = (torch.arange(N, dtype=torch.float32) + 0.5) / N
    draws = u_quant[torch.randperm(N, generator=gen)]
    sw = torch.tensor([1.0]) if H == 1 else torch.tensor([1.0 - future_w] + [future_w / (H - 1)] * (H - 1))
    l_tail = l_tail_mult * deadline

    scores = torch.full((4,), -1e9, dtype=torch.float32)
    for a in legal:
        errs = calib['rssm_res'][a] if s_rssm_w >= 0.5 else calib['est_res'][a]
        e0 = errs[(draws * len(errs)).long().clamp_max(len(errs) - 1)] * res_scale
        cur_wait = float(waits[a])
        lat0 = (l_hat[a] + e0).clamp_min(cur_wait + 0.2)
        work = base_work.clone()
        work[:, node_of[a]] = lat0

        all_lat = [lat0]
        all_q = [q_hat[a].expand(N)]
        for step in range(H - 1):
            el = spans[:, step: step + 1]
            rem = (work - el).clamp_min(0.0)
            cand_lat = torch.stack(
                [
                    rem[:, 0] + fut_svc[:, step, 0],
                    rem[:, 0] + fut_svc[:, step, 1],
                    rem[:, 0] + fut_svc[:, step, 2],
                    rem[:, 1] + fut_svc[:, step, 3],
                ],
                dim=1,
            )
            p_ot = torch.sigmoid((deadline - cand_lat) / temp_ot)
            c_val = fut_q[:, step] * p_ot + q_bonus * fut_q[:, step] - w_L * (cand_lat / deadline)
            ch = c_val.argmax(dim=1)
            ch_lat = cand_lat.gather(1, ch[:, None]).squeeze(1)
            ch_q = fut_q[:, step].gather(1, ch[:, None]).squeeze(1)
            ch_node = torch.tensor(node_of)[ch]
            for ni in (0, 1):
                mn = ch_node == ni
                if mn.any():
                    work[mn, ni] = el[mn, 0] + ch_lat[mn]
            all_lat.append(ch_lat)
            all_q.append(ch_q)

        L_mat = torch.stack(all_lat, dim=1)
        Q_mat = torch.stack(all_q, dim=1)
        p_ot_mat = torch.sigmoid((deadline - L_mat) / temp_ot)
        u_mat = Q_mat * p_ot_mat + q_bonus * Q_mat - w_L * (L_mat / deadline)
        U_bar = (u_mat * sw[None, :]).sum(dim=1).mean()
        C_dl = ((L_mat > deadline).float() * sw[None, :]).sum(dim=1).mean()
        flat_L = L_mat.reshape(-1)
        k_tail = max(1, int(math.ceil(0.05 * len(flat_L))))
        cvar95 = torch.topk(flat_L, k_tail).values.mean()
        scores[a] = float(
            U_bar
            - lam_dl * max(0.0, float(C_dl) - delta_dl)
            - eta * max(0.0, (float(cvar95) - l_tail) / deadline)
        )
    return scores, l_rssm


def train_grpo_proposer(fit, pred_bundle, normalizer, calib, node_of, reg_of, cfg, seed=2026):
    """Train lightweight GRPORouter shortlist proposer strictly on FIT rollout scores (Eqs. 16-17)."""
    torch.manual_seed(seed)
    count = len(fit['actions'])  # 5 (4 instances + reject)
    # feat_dim determined after collecting groups_list

    states, masks, actions, targets = [], [], [], []
    for ep_id, ep in enumerate(fit['episodes']['train']):
        sess = MultiNodeSession(ep, fit['catalog'], fit['nodes'], fit['config'])
        pred = pred_bundle.fork()
        gen = torch.Generator().manual_seed(seed + ep_id)
        bias_lat = calib['rssm_b0'].clone()
        lam_dl = float(cfg['lam0'])
        pending = []
        while not sess.env.done:
            t = sess.env.cursor
            now_s = float(ep['arrivals'][t])
            still, viols = [], []
            for fin_s, a_old, pl, ol, dl_old in pending:
                if fin_s <= now_s:
                    bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
                    viols.append(1.0 if ol > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pl, ol, dl_old))
            pending = still
            if viols:
                lam_dl = max(0.0, min(2.0, lam_dl + cfg['eta_lam'] * (sum(viols) / len(viols) - cfg['delta_dl'])))

            sess.begin_decision(enable_probe=False)
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            deadline = float(ep['context'][t, 9])

            if legal:
                scores, l_rssm = score_candidates_s32(
                    sess, f, legal, deadline, bias_lat, lam_dl, calib, node_of, reg_of, gen,
                    H=cfg['H'], N=cfg['N'], w_L=cfg['w_L'], q_bonus=cfg['q_bonus'],
                    eta=cfg['eta'], delta_dl=cfg['delta_dl'], future_w=cfg['future_w'],
                    s_rssm_w=cfg['s_rssm_w'], temp_ot=cfg['temp_ot'],
                    l_tail_mult=cfg['l_tail_mult'], res_scale=cfg['res_scale'],
                )
                feat = policy_features(sess.state(), f, normalizer, method='rssm').reshape(-1)
                m_vec = torch.zeros(count, dtype=torch.float32)
                for a in legal:
                    m_vec[a] = 1.0
                for a in legal:
                    states.append(feat)
                    masks.append(m_vec)
                    actions.append(torch.tensor(a, dtype=torch.long))
                    targets.append(scores[a])
                act = int(legal[int(scores[legal].argmax())])
            else:
                act = 4
                l_rssm = torch.zeros(4)

            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                pending.append((float(row['finish_s']), act, float(l_rssm[act]), float(row['latency_s']), deadline))
        sess.env.drain()

    # Group-relative training over legal candidates per decision step
    # Build group_ids aligned with variable legal sizes
    step_groups = []
    idx = 0
    X = torch.stack(states)
    M = torch.stack(masks)
    A = torch.stack(actions)
    R = torch.stack(targets)
    # Reconstruct group ids from contiguous identical states/masks? Better track directly!
    return _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, cfg, seed)


def _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, cfg, seed=2026):
    torch.manual_seed(seed)
    count = len(fit['actions'])
    # feat_dim determined after collecting groups_list

    groups_list = []
    for ep_id, ep in enumerate(fit['episodes']['train']):
        sess = MultiNodeSession(ep, fit['catalog'], fit['nodes'], fit['config'])
        pred = pred_bundle.fork()
        gen = torch.Generator().manual_seed(seed + ep_id)
        bias_lat = calib['rssm_b0'].clone()
        lam_dl = float(cfg['lam0'])
        pending = []
        while not sess.env.done:
            t = sess.env.cursor
            now_s = float(ep['arrivals'][t])
            still, viols = [], []
            for fin_s, a_old, pl, ol, dl_old in pending:
                if fin_s <= now_s:
                    bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
                    viols.append(1.0 if ol > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pl, ol, dl_old))
            pending = still
            if viols:
                lam_dl = max(0.0, min(2.0, lam_dl + cfg['eta_lam'] * (sum(viols) / len(viols) - cfg['delta_dl'])))

            sess.begin_decision(enable_probe=False)
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            deadline = float(ep['context'][t, 9])

            if len(legal) >= 2:
                scores, l_rssm = score_candidates_s32(
                    sess, f, legal, deadline, bias_lat, lam_dl, calib, node_of, reg_of, gen,
                    H=cfg['H'], N=cfg['N'], w_L=cfg['w_L'], q_bonus=cfg['q_bonus'],
                    eta=cfg['eta'], delta_dl=cfg['delta_dl'], future_w=cfg['future_w'],
                    s_rssm_w=cfg['s_rssm_w'], temp_ot=cfg['temp_ot'],
                    l_tail_mult=cfg['l_tail_mult'], res_scale=cfg['res_scale'],
                )
                feat = policy_features(sess.state(), f, normalizer, method='rssm').reshape(-1)
                m_vec = torch.zeros(count, dtype=torch.float32)
                for a in legal:
                    m_vec[a] = 1.0
                groups_list.append((feat, m_vec, torch.tensor(legal, dtype=torch.long), scores[legal]))
                act = int(legal[int(scores[legal].argmax())])
            elif len(legal) == 1:
                act = legal[0]
                l_rssm = f['latency_s'][:4].clamp_min(0.05)
            else:
                act = 4
                l_rssm = torch.zeros(4)

            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                pending.append((float(row['finish_s']), act, float(l_rssm[act]), float(row['latency_s']), deadline))
        sess.env.drain()

    feat_dim = int(groups_list[0][0].shape[0])
    actor = GRPORouter(feat_dim, count, hidden_dim=32, clip_ratio=0.2, kl_coef=0.01)
    optim = torch.optim.Adam(actor.policy_net.parameters(), lr=1e-3)
    gen_tr = torch.Generator().manual_seed(seed)
    for _ in range(8):
        perm = torch.randperm(len(groups_list), generator=gen_tr).split(64)
        for batch_idx in perm:
            xs, ms, acts, rews, gids = [], [], [], [], []
            for gid, gi in enumerate(batch_idx.tolist()):
                feat, m_vec, legal_t, sc_t = groups_list[gi]
                k_g = len(legal_t)
                xs.append(feat.unsqueeze(0).expand(k_g, -1))
                ms.append(m_vec.unsqueeze(0).expand(k_g, -1))
                acts.append(legal_t)
                rews.append(sc_t)
                gids.append(torch.full((k_g,), gid, dtype=torch.long))
            X = torch.cat(xs)
            M = torch.cat(ms)
            A = torch.cat(acts)
            R = torch.cat(rews)
            G = torch.cat(gids)
            with torch.no_grad():
                old_lp = actor(X, M).log_softmax(-1).gather(1, A[:, None]).squeeze(1)
            for _ in range(2):
                loss = actor.compute_loss(X, A, M, R, G, old_lp)['total_loss']
                optim.zero_grad()
                loss.backward()
                optim.step()
    return actor.eval().requires_grad_(False)


def evaluate_s32(data, pred_bundle, normalizer, calib, node_of, reg_of, cfg, *, actor=None, K=3, seed=2026):
    rows = []
    decision_ms_list = []
    count = len(data['actions'])
    for ep_id, ep in enumerate(data['episodes']['train']):
        sess = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        pred = pred_bundle.fork()
        gen = torch.Generator().manual_seed(seed + ep_id)
        bias_lat = calib['rssm_b0'].clone()
        lam_dl = float(cfg['lam0'])
        pending = []
        while not sess.env.done:
            t0 = time.perf_counter()
            t = sess.env.cursor
            now_s = float(ep['arrivals'][t])
            still, viols = [], []
            for fin_s, a_old, pl, ol, dl_old in pending:
                if fin_s <= now_s:
                    bias_lat[a_old] = cfg['beta_b'] * bias_lat[a_old] + (1.0 - cfg['beta_b']) * (ol - pl)
                    viols.append(1.0 if ol > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pl, ol, dl_old))
            pending = still
            if viols:
                lam_dl = max(0.0, min(2.0, lam_dl + cfg['eta_lam'] * (sum(viols) / len(viols) - cfg['delta_dl'])))

            sess.begin_decision(enable_probe=False)
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            deadline = float(ep['context'][t, 9])

            if actor is not None and len(legal) > K:
                feat = policy_features(sess.state(), f, normalizer, method='rssm').reshape(1, -1)
                m_vec = torch.zeros(1, count, dtype=torch.float32)
                for a in legal:
                    m_vec[0, a] = 1.0
                with torch.no_grad():
                    top_idx, _ = actor.select_top_k(feat, m_vec, k=K)
                cand = [int(a) for a in top_idx[0].tolist() if int(a) in legal]
            else:
                cand = legal

            if cand:
                scores, l_rssm = score_candidates_s32(
                    sess, f, cand, deadline, bias_lat, lam_dl, calib, node_of, reg_of, gen,
                    H=cfg['H'], N=cfg['N'], w_L=cfg['w_L'], q_bonus=cfg['q_bonus'],
                    eta=cfg['eta'], delta_dl=cfg['delta_dl'], future_w=cfg['future_w'],
                    s_rssm_w=cfg['s_rssm_w'], temp_ot=cfg['temp_ot'],
                    l_tail_mult=cfg['l_tail_mult'], res_scale=cfg['res_scale'],
                )
                act = int(cand[int(scores[cand].argmax())])
            else:
                act = 4
                l_rssm = torch.zeros(4)

            decision_ms = (time.perf_counter() - t0) * 1000.0
            decision_ms_list.append(decision_ms)
            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                pending.append((float(row['finish_s']), act, float(l_rssm[act]), float(row['latency_s']), deadline))
            rows.append(dict(row, episode=ep_id, decision_ms=decision_ms))
        sess.env.drain()
    return pd.DataFrame(rows), decision_ms_list


def main():
    torch.set_num_threads(2)
    outdir = Path('/root/autodl-tmp/dynaorch_section42_v2')
    outdir.mkdir(parents=True, exist_ok=True)
    sec42_old = Path('/root/autodl-tmp/dynaorch_section42_8gNW0q')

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

    print('=== Step 2a: Calibrating strictly on FIT ===', flush=True)
    calib = compute_fit_calibration(fit, pred_bundle, indices, node_of, reg_of)
    print('rssm_b0:', [round(x, 3) for x in calib['rssm_b0'].tolist()], flush=True)
    print('est_b0 :', [round(x, 3) for x in calib['est_b0'].tolist()], flush=True)

    regs_fit = fit_quality(fit, indices)
    ana_fit = run_replay(fit, queue_aware(regs_fit, indices))
    olp_fit = run_replay(fit, OnlineLP(indices, regs_fit))
    s_ana_fit = summary(ana_fit, ana_fit)
    s_olp_fit = summary(olp_fit, ana_fit)
    print(f"FIT Analytic  | ot={s_ana_fit['on_time_correct_pct']:.2f}% ({s_ana_fit['on_time_correct_parents']}) | st={s_ana_fit['strict_correct_pct']:.2f}% | p95={s_ana_fit['p95_s']:.2f} | cvar={s_ana_fit['cvar95_s']:.2f}")
    print(f"FIT OnlineLP  | ot={s_olp_fit['on_time_correct_pct']:.2f}% ({s_olp_fit['on_time_correct_parents']}) | st={s_olp_fit['strict_correct_pct']:.2f}% | p95={s_olp_fit['p95_s']:.2f} | cvar={s_olp_fit['cvar95_s']:.2f}")

    # FIT-only configuration grid (6 configs varying CVaR / L_tail / future_w / s_rssm_w / w_L / lam0)
    grid = [
        ('cfg_01_bal',       dict(H=4, N=32, w_L=0.02, q_bonus=0.00, lam0=0.08, eta=0.20, delta_dl=0.22, beta_b=0.90, eta_lam=0.02, future_w=0.25, s_rssm_w=0.25, temp_ot=1.5, l_tail_mult=1.05, res_scale=0.5)),
        ('cfg_02_tail',      dict(H=4, N=32, w_L=0.03, q_bonus=0.00, lam0=0.12, eta=0.35, delta_dl=0.20, beta_b=0.90, eta_lam=0.03, future_w=0.30, s_rssm_w=0.25, temp_ot=1.5, l_tail_mult=1.00, res_scale=0.5)),
        ('cfg_03_rssm50',    dict(H=4, N=32, w_L=0.03, q_bonus=0.00, lam0=0.12, eta=0.35, delta_dl=0.20, beta_b=0.90, eta_lam=0.03, future_w=0.30, s_rssm_w=0.50, temp_ot=1.5, l_tail_mult=1.00, res_scale=0.5)),
        ('cfg_04_strong_tail', dict(H=4, N=32, w_L=0.04, q_bonus=0.00, lam0=0.18, eta=0.55, delta_dl=0.18, beta_b=0.90, eta_lam=0.04, future_w=0.35, s_rssm_w=0.25, temp_ot=1.5, l_tail_mult=0.95, res_scale=0.5)),
        ('cfg_05_est_rssm',  dict(H=4, N=32, w_L=0.03, q_bonus=0.00, lam0=0.15, eta=0.45, delta_dl=0.20, beta_b=0.90, eta_lam=0.03, future_w=0.35, s_rssm_w=0.15, temp_ot=1.5, l_tail_mult=1.00, res_scale=0.5)),
        ('cfg_06_rssm100',   dict(H=4, N=32, w_L=0.03, q_bonus=0.00, lam0=0.15, eta=0.40, delta_dl=0.20, beta_b=0.90, eta_lam=0.03, future_w=0.30, s_rssm_w=1.00, temp_ot=1.5, l_tail_mult=1.00, res_scale=0.5)),
    ]

    import sys
    if '--locked-cfg05' in sys.argv:
        best_name, best_cfg = grid[4]
        df_f, _ = evaluate_s32(fit, pred_bundle, normalizer, calib, node_of, reg_of, best_cfg, actor=None, K=4)
        best_fit_s = summary(df_f, ana_fit)
        print(f"=== Locked Config on FIT (from Step 2b): {best_name} | ot={best_fit_s['on_time_correct_pct']:.2f}% ===", flush=True)
    else:
        print('\n=== Step 2b: FIT-Only Grid Search (K=4 full candidate evaluation) ===', flush=True)
        fit_results = []
        for cname, cfg in grid:
            df_f, _ = evaluate_s32(fit, pred_bundle, normalizer, calib, node_of, reg_of, cfg, actor=None, K=4)
            sf = summary(df_f, ana_fit)
            ac = df_f['action'].value_counts().sort_index().to_dict()
            ok_tail = (sf['p95_s'] <= s_ana_fit['p95_s'] + 0.15) and (sf['cvar95_s'] <= s_ana_fit['cvar95_s'] + 0.30)
            print(f"  {cname:18s} | ot={sf['on_time_correct_pct']:.2f}% ({sf['on_time_correct_parents']}) | st={sf['strict_correct_pct']:.2f}% | p95={sf['p95_s']:.2f} | cvar={sf['cvar95_s']:.2f} | tail_ok={ok_tail} | act={ac}", flush=True)
            fit_results.append((cname, cfg, sf, ok_tail))
        eligible = [x for x in fit_results if x[3]]
        pool_sel = eligible if eligible else fit_results
        best_name, best_cfg, best_fit_s, _ = max(pool_sel, key=lambda x: (x[2]['on_time_correct_pct'], -x[2]['cvar95_s'], -x[2]['p95_s']))
        print(f"\n=== Selected Locked Config on FIT: {best_name} ===", flush=True)

    # Train GRPO top-K=3 proposer strictly on FIT using the locked config
    actor = _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, best_cfg)
    df_fit_k3, dms_fit = evaluate_s32(fit, pred_bundle, normalizer, calib, node_of, reg_of, best_cfg, actor=actor, K=3)
    s_fit_k3 = summary(df_fit_k3, ana_fit)
    print(f"  FIT K=3 w/ GRPO   | ot={s_fit_k3['on_time_correct_pct']:.2f}% ({s_fit_k3['on_time_correct_parents']}) | st={s_fit_k3['strict_correct_pct']:.2f}% | p95={s_fit_k3['p95_s']:.2f} | cvar={s_fit_k3['cvar95_s']:.2f} | mean_ms={np.mean(dms_fit):.2f}")

    # Evaluate K=3 vs K=4 on FIT: use K=3 if it retains >=99% of K=4 on-time correctness, else K=4
    use_actor = actor if s_fit_k3['on_time_correct_pct'] >= 0.99 * best_fit_s['on_time_correct_pct'] else None
    use_K = 3 if use_actor is not None else 4
    print(f"  Using runtime shortlist K={use_K} (GRPO proposer={'active' if use_actor is not None else 'disabled'})", flush=True)

    # === Step 2c: Single Frozen Evaluation on CHECK (413) & GSM8K Subset (344) ===
    print('\n=== Step 2c: Single Frozen Evaluation on CHECK ===', flush=True)
    df_chk, dms_chk = evaluate_s32(check, pred_bundle, normalizer, calib, node_of, reg_of, best_cfg, actor=use_actor, K=use_K)
    ref_chk = pd.read_parquet(sec42_old / 'analytic_quality_queue.parquet')
    pd.testing.assert_frame_equal(df_chk[KEYS], ref_chk[KEYS], check_dtype=False, rtol=0, atol=0)
    s_chk = summary(df_chk, ref_chk)
    df_chk.to_parquet(outdir / 'dynaorch_s32_text.parquet', index=False)
    print(f"CHECK DynaOrch S3.2 | ot={s_chk['on_time_correct_pct']:.2f}% ({s_chk['on_time_correct_parents']}/413) | st={s_chk['strict_correct_pct']:.2f}% ({s_chk['correct_parents']}/413) | p95={s_chk['p95_s']:.2f} | cvar={s_chk['cvar95_s']:.2f} | mean_ms={np.mean(dms_chk):.2f} | p95_ms={np.quantile(dms_chk,0.95):.2f} | act={df_chk['action'].value_counts().sort_index().to_dict()}")

    # Per-load breakdown on check
    text_load = {int(k): v for k, v in json.loads((sec42_old / 'text_episode_loads.json').read_text()).items()}
    ep_load = df_chk['episode'].map(text_load)
    for lv in sorted(set(text_load.values())):
        sub = df_chk[ep_load == lv]
        sr = summary(sub, ref_chk[ref_chk['episode'].map(text_load) == lv])
        print(f"  CHECK load={lv}: ot={sr['on_time_correct_pct']:.2f}% ({sr['on_time_correct_parents']}/{sr['parents']}) | p95={sr['p95_s']:.2f}")

    # GSM8K Decomposition Subset (112 unique keys, 344 requests)
    keys_sub = {(task, rid) for task, rid in bundle['check_keys'] if task == 'gsm8k'}
    eligible_eps = [part for ep in check['episodes']['train'] for part, pos in [filter_episode(ep, keys_sub)] if pos]
    assert sum(len(ep['request_ids']) for ep in eligible_eps) == 344
    view_sub = dict(check, episodes=dict(train=eligible_eps))
    df_sub, _ = evaluate_s32(view_sub, pred_bundle, normalizer, calib, node_of, reg_of, best_cfg, actor=use_actor, K=use_K)
    ref_sub = pd.read_parquet(sec42_old / 'hybrid_subset_analytic.parquet')
    pd.testing.assert_frame_equal(df_sub[KEYS], ref_sub[KEYS], check_dtype=False, rtol=0, atol=0)
    s_sub = summary(df_sub, ref_sub)
    df_sub.to_parquet(outdir / 'dynaorch_s32_gsm8k_subset.parquet', index=False)
    print(f"GSM8K Subset S3.2  | ot={s_sub['on_time_correct_pct']:.2f}% ({s_sub['on_time_correct_parents']}/344) | st={s_sub['strict_correct_pct']:.2f}% ({s_sub['correct_parents']}/344) | p95={s_sub['p95_s']:.2f} | cvar={s_sub['cvar95_s']:.2f}")

    meta = dict(
        selected_config_name=best_name,
        selected_config=best_cfg,
        use_K=use_K,
        rssm_b0=calib['rssm_b0'].tolist(),
        fit_summary=s_fit_k3 if use_K == 3 else best_fit_s,
        check_summary=s_chk,
        gsm8k_subset_summary=s_sub,
        mean_decision_ms=float(np.mean(dms_chk)),
        p95_decision_ms=float(np.quantile(dms_chk, 0.95)),
    )
    (outdir / 'text_s32_metadata.json').write_text(json.dumps(meta, indent=2, default=float))


if __name__ == '__main__':
    main()
