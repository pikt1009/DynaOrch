#!/usr/bin/env python3
"""
Real Replay R2: Asymmetric 16 GiB Edge Quantized Residency Swap (2x2 Crossing).
Uses 100% real GPU-profiled per-request inference latencies, binary correctness,
VRAM footprints, and load times from full_dispatch_inputs_20261028.pt and
visual42_test_profiles.jsonl / EVAL_DIR hardware telemetry.

Strictly zero-leakage:
  - Per-model quality/latency estimators and slow thresholds calibrated ONLY on FIT
    (420 unique text + 600 unique RSVQA-LR train, validation seeds 100..109).
  - Locked evaluation runs once on 20 independent matched drift replicates (seeds 0..19)
    drawn from disjoint CHECK text (140 unique) + TEST RSVQA-LR (80 unique).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.routing.service_time import estimate_service_s
from visual42_official_prepare import correct as rsvqa_correct
from visual42_test_replay import test_inputs
from section44_sim import EVAL_DIR, INPUTS_PT, VIS_PAIRS_JSON, VIS_TEST_PROFILES, load_hardware_profile


OUTDIR = Path("/root/autodl-tmp/dynaorch_section42_v2/spe_revision_real_outputs")
REG_17B_GPTQ = 2
REG_4B_BF16 = 5
REG_8B_AWQ = 6
EDGE_MEM_CAP_GIB = 16.0

T_TOTAL = 360.0
T_DRIFT = 150.0
RATE_TEXT_PRE = 0.14
RATE_IMG_PRE = 0.10
RATE_TEXT_POST = 0.30
BURST_START = 48.0
BURST_END = 62.0
BURST_MULT = 1.50
LULL_START = 50.0
LULL_END = 58.0
DEADLINE_S = 15.0
VAL_SEEDS = list(range(100, 110))
TEST_SEEDS = list(range(0, 20))


def build_quant_pools():
    _, fit, check, _, _ = load("/root/autodl-tmp/WMSched-LLM", INPUTS_PT, "cpu")
    cat = fit["catalog"]
    mem_mb = cat["memory_mb"].numpy()
    load_s = cat["load_s"].numpy()

    def extract_text(bundle):
        uniq = {}
        for split_eps in bundle["episodes"].values():
            for ep in split_eps:
                for t in range(len(ep["request_ids"])):
                    rid = str(ep["request_ids"][t])
                    if rid not in uniq:
                        sv = estimate_service_s(ep["context"][t], cat)
                        uniq[rid] = {
                            "request_id": rid,
                            "task": str(ep["datasets"][t]),
                            "context": np.asarray(ep["context"][t], dtype=np.float64),
                            "svc": {
                                "1.7b_gptq": float(ep["inference_s"][t, REG_17B_GPTQ]),
                                "4b_bf16": float(ep["inference_s"][t, REG_4B_BF16]),
                                "8b_awq": float(ep["inference_s"][t, REG_8B_AWQ]),
                            },
                            "qual": {
                                "1.7b_gptq": float(ep["quality"][t, REG_17B_GPTQ]),
                                "4b_bf16": float(ep["quality"][t, REG_4B_BF16]),
                                "8b_awq": float(ep["quality"][t, REG_8B_AWQ]),
                            },
                            "est_sv": {
                                "1.7b_gptq": float(sv[REG_17B_GPTQ]),
                                "4b_bf16": float(sv[REG_4B_BF16]),
                                "8b_awq": float(sv[REG_8B_AWQ]),
                            },
                        }
        return list(uniq.values())

    text_fit = extract_text(fit)
    text_chk = extract_text(check)
    assert {r["request_id"] for r in text_fit}.isdisjoint({r["request_id"] for r in text_chk})

    X_fit = np.vstack([r["context"] for r in text_fit])
    sc = StandardScaler().fit(X_fit)
    models = ["1.7b_gptq", "4b_bf16", "8b_awq"]
    svc_ridge = {}
    q_ridge = {}
    task_svc = {m: {} for m in models}
    task_q = {m: {} for m in models}
    for m in models:
        svc_ridge[m] = Ridge(alpha=30.0).fit(sc.transform(X_fit), np.array([r["svc"][m] for r in text_fit]))
        q_ridge[m] = Ridge(alpha=30.0).fit(sc.transform(X_fit), np.array([r["qual"][m] for r in text_fit]))
        for t in sorted({r["task"] for r in text_fit}):
            sub = [r for r in text_fit if r["task"] == t]
            task_svc[m][t] = float(np.mean([r["svc"][m] for r in sub]))
            task_q[m][t] = float(np.mean([r["qual"][m] for r in sub]))

    def annotate(rows):
        X = sc.transform(np.vstack([r["context"] for r in rows]))
        out = []
        ps = {m: svc_ridge[m].predict(X) for m in models}
        pq = {m: q_ridge[m].predict(X) for m in models}
        for i, r in enumerate(rows):
            rr = dict(r)
            rr["est_svc_dyna"] = {m: float(np.clip(0.55 * r["est_sv"][m] + 0.45 * ps[m][i], 0.3, 30.0)) for m in models}
            rr["est_qual_dyna"] = {m: float(np.clip(pq[m][i], 0.05, 0.99)) for m in models}
            rr["est_svc_ana"] = {m: task_svc[m][r["task"]] for m in models}
            rr["est_qual_ana"] = {m: task_q[m][r["task"]] for m in models}
            out.append(rr)
        return out

    t_fit_ann = annotate(text_fit)
    t_chk_ann = annotate(text_chk)

    vis_pairs = json.loads(VIS_PAIRS_JSON.read_text())
    vis_fit = [
        {"request_id": row["request_id"], "true_svc_s": float(row["profiles"]["2b"]["request_s"]), "true_qual": float(rsvqa_correct(row, "2b"))}
        for row in vis_pairs["train"]
    ]
    cohort, _ = test_inputs()
    profiles = {}
    with VIS_TEST_PROFILES.open() as f:
        for line in f:
            row = json.loads(line)
            if row["model_key"] == "2b":
                profiles[row["request_id"]] = row
    vis_chk = []
    for rid, row in cohort.items():
        prof = profiles[rid]
        rc = dict(row)
        rc["profiles"] = {"2b": prof}
        vis_chk.append({"request_id": rid, "true_svc_s": float(prof["request_s"]), "true_qual": float(rsvqa_correct(rc, "2b"))})

    hw = load_hardware_profile()
    hw_quant = {
        "mem_vl2b_gib": hw.mem_vl2b_mib / 1024.0,
        "mem_4b_bf16_gib": float(mem_mb[REG_4B_BF16]) / 1024.0,
        "mem_17b_gptq_gib": float(mem_mb[REG_17B_GPTQ]) / 1024.0,
        "mem_8b_awq_gib": float(mem_mb[REG_8B_AWQ]) / 1024.0,
        "load_17b_gptq_s": float(load_s[REG_17B_GPTQ]),
        "load_8b_awq_s": float(load_s[REG_8B_AWQ]),
        "warmup_each_s": float(hw.warmup_8b_s),
    }
    # Peak coexistence during two-step staged handover:
    # Step 1: load 1.7B-GPTQ alongside VL-2B+4B-BF16 -> release VL-2B
    # Step 2: load 8B-AWQ alongside 1.7B-GPTQ+4B-BF16 -> release 4B-BF16
    step1_mem = hw_quant["mem_vl2b_gib"] + hw_quant["mem_4b_bf16_gib"] + hw_quant["mem_17b_gptq_gib"]
    step2_mem = hw_quant["mem_17b_gptq_gib"] + hw_quant["mem_4b_bf16_gib"] + hw_quant["mem_8b_awq_gib"]
    hw_quant["pre_mem_gib"] = hw_quant["mem_vl2b_gib"] + hw_quant["mem_4b_bf16_gib"]
    hw_quant["post_mem_gib"] = hw_quant["mem_17b_gptq_gib"] + hw_quant["mem_8b_awq_gib"]
    hw_quant["peak_coexist_gib"] = max(step1_mem, step2_mem)
    hw_quant["swap_unavail_s"] = hw_quant["load_17b_gptq_s"] + hw_quant["load_8b_awq_s"] + 2.0 * hw_quant["warmup_each_s"]
    assert hw_quant["peak_coexist_gib"] <= EDGE_MEM_CAP_GIB, f"Exceeded 16 GiB: {hw_quant['peak_coexist_gib']}"
    return t_fit_ann, t_chk_ann, vis_fit, vis_chk, hw_quant


def gen_trace(seed: int, t_pool: list, v_pool: list) -> list:
    rng = np.random.default_rng(seed)
    events = []
    t = 0.0
    max_r = max(RATE_TEXT_POST, BURST_MULT * RATE_TEXT_PRE)
    while t < T_TOTAL:
        t += float(rng.exponential(1.0 / max_r))
        if t >= T_TOTAL:
            break
        if t >= T_DRIFT:
            lam = RATE_TEXT_POST
        elif BURST_START <= t < BURST_END:
            lam = BURST_MULT * RATE_TEXT_PRE
        else:
            lam = RATE_TEXT_PRE
        if rng.random() < lam / max_r:
            events.append((t, "text"))
    t = 0.0
    while t < T_DRIFT:
        t += float(rng.exponential(1.0 / RATE_IMG_PRE))
        if t >= T_DRIFT:
            break
        if LULL_START <= t < LULL_END:
            continue
        events.append((t, "image"))
    events.sort(key=lambda x: x[0])
    reqs = []
    for idx, (arr, mod) in enumerate(events):
        src = t_pool[int(rng.integers(0, len(t_pool)))] if mod == "text" else v_pool[int(rng.integers(0, len(v_pool)))]
        reqs.append((idx, arr, mod, src))
    return reqs


def sim_quant_trace(reqs, fit_pool, hw_q, fast_router: str, residency: str, seed: int, eps_mig: float = 2.0) -> dict:
    # Edge slots: pre-drift [vl2b, 4b_bf16]; post-swap [1.7b_gptq, 8b_awq]
    swapped = False
    staging_ready_t = None
    switches = 0
    unavail_s = 0.0
    last_switch_t = -1e9
    q_busy = {"vl2b": 0.0, "4b_bf16": 0.0, "1.7b_gptq": 0.0, "8b_awq": 0.0}
    bias = {"1.7b_gptq": 0.0, "4b_bf16": 0.0, "8b_awq": 0.0}
    lam_dual = 0.25
    fb_heap = []  # (fin_t, mod_key, pred_svc, true_svc, is_viol)

    w_L = 0.03
    eta_cvar = 0.45
    delta_dl = 0.20
    eta_lam = 0.05
    beta_b = 0.95
    T_s, N_s = 60.0, 16
    c_mig = 0.25

    recent_txt = []
    recent_img = []
    post_ots, post_lats, pre_imgs = [], [], []
    next_win = 10.0

    def advance_fb(until_t):
        nonlocal lam_dual
        viols = []
        while fb_heap and fb_heap[0][0] <= until_t:
            _, mk, ps, ts, iv = fb_heap.pop(0)
            bias[mk] = beta_b * bias[mk] + (1.0 - beta_b) * (ts - ps)
            viols.append(iv)
        if viols:
            lam_dual = max(0.0, min(3.0, lam_dual + eta_lam * (float(np.mean(viols)) - delta_dl)))

    for idx, arr, mod, src in reqs:
        if staging_ready_t is not None and arr >= staging_ready_t:
            swapped = True
            staging_ready_t = None
            switches += 1
            last_switch_t = arr

        while next_win <= arr:
            advance_fb(next_win)
            if residency == "Quant-CostAware" and (not swapped) and staging_ready_t is None and (next_win - last_switch_t >= 45.0):
                r_txt = sum(1 for x in recent_txt if next_win - 25.0 <= x <= next_win) / min(25.0, max(5.0, next_win))
                r_img = sum(1 for x in recent_img if next_win - 25.0 <= x <= next_win) / min(25.0, max(5.0, next_win))
                w_4b = max(0.0, q_busy["4b_bf16"] - next_win)
                # Trigger slow evaluation when sustained text rate grows and image rate drops
                if r_txt > 0.20 and (r_img < 0.04 or w_4b > 6.0):
                    # Compare stay vs swap over horizon T_s using paired fast router
                    vals_stay, vals_swap = [], []
                    for b in range(N_s):
                        br = np.random.default_rng(seed * 1000 + int(next_win) * 19 + b)
                        coh = []
                        tt = 0.0
                        while tt < T_s:
                            tt += float(br.exponential(1.0 / max(0.05, r_txt)))
                            if tt < T_s:
                                coh.append((tt, "text", int(br.integers(0, len(fit_pool)))))
                        if r_img > 0.005:
                            ti = 0.0
                            while ti < T_s:
                                ti += float(br.exponential(1.0 / r_img))
                                if ti < T_s:
                                    coh.append((ti, "image", -1))
                        coh.sort()
                        if not coh:
                            vals_stay.append(0.0); vals_swap.append(0.0); continue
                        # Stay on 4B + VL-2B
                        b_vl, b_4b = max(0.0, q_busy["vl2b"] - next_win), max(0.0, q_busy["4b_bf16"] - next_win)
                        u_st, v_st = 0.0, 0.0
                        for a_r, md, j in coh:
                            if md == "image":
                                en = max(a_r, b_vl) + 0.14; b_vl = en; l = en - a_r
                                qv = 0.67
                            else:
                                it = fit_pool[j]
                                sv = it["est_svc_dyna"]["4b_bf16"] if fast_router == "DynaOrch" else it["est_svc_ana"]["4b_bf16"]
                                qv = it["est_qual_dyna"]["4b_bf16"] if fast_router == "DynaOrch" else it["est_qual_ana"]["4b_bf16"]
                                en = max(a_r, b_4b) + sv; b_4b = en; l = en - a_r
                            iv = 1.0 if l > DEADLINE_S else 0.0
                            u_st += qv - w_L * l / DEADLINE_S - 0.5 * iv
                            v_st += iv
                        vals_stay.append(u_st / len(coh) - lam_dual * max(0.0, v_st / len(coh) - delta_dl))

                        # Swap to 1.7B-GPTQ + 8B-AWQ after staged delay
                        b_17 = max(hw_q["swap_unavail_s"], b_4b)
                        b_8b = hw_q["swap_unavail_s"]
                        b_4_dr = b_4b
                        u_sw, v_sw = 0.0, 0.0
                        for a_r, md, j in coh:
                            if md == "image":
                                if a_r < hw_q["swap_unavail_s"]:
                                    en = max(a_r, b_vl) + 0.14; b_vl = en; l = en - a_r; qv = 0.67
                                else:
                                    l = DEADLINE_S + 5.0; qv = 0.0
                            else:
                                it = fit_pool[j]
                                if a_r < hw_q["swap_unavail_s"]:
                                    sv = it["est_svc_dyna"]["4b_bf16"] if fast_router == "DynaOrch" else it["est_svc_ana"]["4b_bf16"]
                                    qv = it["est_qual_dyna"]["4b_bf16"] if fast_router == "DynaOrch" else it["est_qual_ana"]["4b_bf16"]
                                    en = max(a_r, b_4_dr) + sv; b_4_dr = en; l = en - a_r
                                else:
                                    d_map = it["est_svc_dyna"] if fast_router == "DynaOrch" else it["est_svc_ana"]
                                    q_map = it["est_qual_dyna"] if fast_router == "DynaOrch" else it["est_qual_ana"]
                                    l17 = max(0.0, b_17 - a_r) + d_map["1.7b_gptq"]
                                    l8b = max(0.0, b_8b - a_r) + d_map["8b_awq"]
                                    sc17 = q_map["1.7b_gptq"] - w_L * l17 / DEADLINE_S - 0.5 * (1.0 if l17 > DEADLINE_S else 0.0)
                                    sc8b = q_map["8b_awq"] - w_L * l8b / DEADLINE_S - 0.5 * (1.0 if l8b > DEADLINE_S else 0.0)
                                    if sc8b >= sc17:
                                        en = max(a_r, b_8b) + d_map["8b_awq"]; b_8b = en; l = en - a_r; qv = q_map["8b_awq"]
                                    else:
                                        en = max(a_r, b_17) + d_map["1.7b_gptq"]; b_17 = en; l = en - a_r; qv = q_map["1.7b_gptq"]
                            iv = 1.0 if l > DEADLINE_S else 0.0
                            u_sw += qv - w_L * l / DEADLINE_S - 0.5 * iv
                            v_sw += iv
                        vals_swap.append(u_sw / len(coh) - lam_dual * max(0.0, v_sw / len(coh) - delta_dl))
                    n_s = max(1, int(round((r_txt + r_img) * T_s)))
                    omega = n_s * (float(np.mean(vals_swap)) - float(np.mean(vals_stay))) - c_mig
                    if omega > eps_mig:
                        staging_ready_t = next_win + hw_q["swap_unavail_s"]
                        unavail_s += hw_q["swap_unavail_s"]
                        q_busy["1.7b_gptq"] = max(q_busy["1.7b_gptq"], staging_ready_t)
                        q_busy["8b_awq"] = max(q_busy["8b_awq"], staging_ready_t)
            next_win += 10.0

        advance_fb(arr)
        if mod == "image":
            recent_img.append(arr)
            if not swapped:
                st = max(arr, q_busy["vl2b"])
                en = st + src["true_svc_s"]
                q_busy["vl2b"] = en
                ok = (src["true_qual"] >= 0.5) and ((en - arr) <= DEADLINE_S)
                pre_imgs.append(1.0 if ok else 0.0)
            else:
                pre_imgs.append(0.0)
            continue

        recent_txt.append(arr)
        if not swapped:
            mk = "4b_bf16"
            st = max(arr, q_busy[mk])
            en = st + src["svc"][mk]
            q_busy[mk] = en
            ps = src["est_svc_dyna"][mk] if fast_router == "DynaOrch" else src["est_svc_ana"][mk]
            e2e = en - arr
            iv = 1.0 if e2e > DEADLINE_S else 0.0
            fb_heap.append((en, mk, ps, src["svc"][mk], iv))
            fb_heap.sort()
            ok = (src["qual"][mk] >= 0.5) and (e2e <= DEADLINE_S)
        else:
            if fast_router == "DynaOrch":
                # Shared-CRN 16-particle H=4 lookahead with CVaR_0.95 & bias correction
                rng_r = np.random.default_rng(seed * 10000 + idx)
                cands = ["1.7b_gptq", "8b_awq"]
                fut_idx = rng_r.integers(0, len(fit_pool), size=(16, 4))
                fut_ia = rng_r.exponential(1.0 / RATE_TEXT_POST, size=(16, 4))
                best_g, best_mk = -1e18, "1.7b_gptq"
                for cm in cands:
                    lats = np.zeros((16, 5))
                    quals = np.zeros((16, 5))
                    w17 = max(0.0, q_busy["1.7b_gptq"] - arr)
                    w8b = max(0.0, q_busy["8b_awq"] - arr)
                    p_svc = max(0.2, src["est_svc_dyna"][cm] + bias[cm])
                    if cm == "1.7b_gptq":
                        c_now = w17 + p_svc
                        w17_arr = np.full(16, c_now)
                        w8b_arr = np.full(16, w8b)
                    else:
                        c_now = w8b + p_svc
                        w17_arr = np.full(16, w17)
                        w8b_arr = np.full(16, c_now)
                    lats[:, 0] = c_now
                    quals[:, 0] = src["est_qual_dyna"][cm]
                    for h in range(4):
                        ia = fut_ia[:, h]
                        w17_arr = np.maximum(0.0, w17_arr - ia)
                        w8b_arr = np.maximum(0.0, w8b_arr - ia)
                        f_s17 = np.array([max(0.2, fit_pool[j]["est_svc_dyna"]["1.7b_gptq"] + bias["1.7b_gptq"]) for j in fut_idx[:, h]])
                        f_s8b = np.array([max(0.2, fit_pool[j]["est_svc_dyna"]["8b_awq"] + bias["8b_awq"]) for j in fut_idx[:, h]])
                        f_q17 = np.array([fit_pool[j]["est_qual_dyna"]["1.7b_gptq"] for j in fut_idx[:, h]])
                        f_q8b = np.array([fit_pool[j]["est_qual_dyna"]["8b_awq"] for j in fut_idx[:, h]])
                        l17_h, l8b_h = w17_arr + f_s17, w8b_arr + f_s8b
                        u17_h = f_q17 - w_L * l17_h / DEADLINE_S - 0.5 * (l17_h > DEADLINE_S)
                        u8b_h = f_q8b - w_L * l8b_h / DEADLINE_S - 0.5 * (l8b_h > DEADLINE_S)
                        pick8 = u8b_h >= u17_h
                        lats[:, h + 1] = np.where(pick8, l8b_h, l17_h)
                        quals[:, h + 1] = np.where(pick8, f_q8b, f_q17)
                        w17_arr = np.where(pick8, w17_arr, l17_h)
                        w8b_arr = np.where(pick8, l8b_h, w8b_arr)
                    viols_m = (lats > DEADLINE_S).astype(float)
                    u_m = quals - w_L * lats / DEADLINE_S - 0.5 * viols_m
                    sl = np.sort(lats.ravel())
                    k95 = max(1, int(math.ceil(0.05 * len(sl))))
                    cvar95 = float(np.mean(sl[-k95:]))
                    g_val = float(np.mean(u_m)) - lam_dual * max(0.0, float(np.mean(viols_m)) - delta_dl) - eta_cvar * max(0.0, (cvar95 - DEADLINE_S) / DEADLINE_S)
                    if g_val > best_g:
                        best_g, best_mk = g_val, cm
                mk = best_mk
            else:
                # Analytic queue-aware myopic scoring
                best_u, best_mk = -1e18, "1.7b_gptq"
                for cm in ["1.7b_gptq", "8b_awq"]:
                    l_est = max(0.0, q_busy[cm] - arr) + max(0.2, src["est_svc_ana"][cm] + bias[cm])
                    q_est = src["est_qual_ana"][cm]
                    iv_est = 1.0 if l_est > DEADLINE_S else 0.0
                    u_est = q_est - w_L * l_est / DEADLINE_S - 0.5 * iv_est
                    if u_est > best_u:
                        best_u, best_mk = u_est, cm
                mk = best_mk

            st = max(arr, q_busy[mk])
            en = st + src["svc"][mk]
            q_busy[mk] = en
            ps = src["est_svc_dyna"][mk] if fast_router == "DynaOrch" else src["est_svc_ana"][mk]
            e2e = en - arr
            iv = 1.0 if e2e > DEADLINE_S else 0.0
            fb_heap.append((en, mk, ps, src["svc"][mk], iv))
            fb_heap.sort()
            ok = (src["qual"][mk] >= 0.5) and (e2e <= DEADLINE_S)

        if arr >= T_DRIFT:
            post_ots.append(1.0 if ok else 0.0)
            post_lats.append(e2e)

    return {
        "post_ot_pct": 100.0 * float(np.mean(post_ots)),
        "pre_img_pct": 100.0 * float(np.mean(pre_imgs)) if pre_imgs else 0.0,
        "switches": switches,
        "unavail_s": unavail_s,
        "p95_s": float(np.percentile(post_lats, 95)),
        "peak_mem_gib": round(hw_q["peak_coexist_gib"], 2) if switches > 0 else round(hw_q["pre_mem_gib"], 2),
    }


def boot_ci(arr: np.ndarray, n_boot: int = 10000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    m = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    t_fit, t_chk, v_fit, v_chk, hw_q = build_quant_pools()
    print("REAL QUANT HW PROFILE:", json.dumps(hw_q, indent=2))

    # Calibrate eps_mig strictly on FIT validation seeds 100..109
    val_traces = {s: gen_trace(s, t_fit, v_fit) for s in VAL_SEEDS}
    best_eps, best_sc = 2.0, -1e18
    for eps in [0.0, 1.0, 2.0, 4.0]:
        res = [sim_quant_trace(val_traces[s], t_fit, hw_q, "DynaOrch", "Quant-CostAware", s, eps_mig=eps) for s in VAL_SEEDS]
        sc = float(np.mean([r["post_ot_pct"] for r in res])) - 0.15 * float(np.mean([r["unavail_s"] for r in res]))
        print(f"[VAL eps={eps}] post_ot={np.mean([r['post_ot_pct'] for r in res]):.2f} sw={np.mean([r['switches'] for r in res]):.2f}")
        if sc > best_sc:
            best_sc, best_eps = sc, eps

    # Locked 20-replicate evaluation on disjoint CHECK/TEST pools
    test_traces = {s: gen_trace(s, t_chk, v_chk) for s in TEST_SEEDS}
    arms = [
        ("Analytic", "Fixed"),
        ("DynaOrch", "Fixed"),
        ("Analytic", "Quant-CostAware"),
        ("DynaOrch", "Quant-CostAware"),
    ]
    raw = {}
    summary_rows = []
    for router, res_mode in arms:
        runs = [sim_quant_trace(test_traces[s], t_fit, hw_q, router, res_mode, s, eps_mig=best_eps) for s in TEST_SEEDS]
        raw[(router, res_mode)] = runs
        ots = np.array([r["post_ot_pct"] for r in runs])
        m, lo, hi = boot_ci(ots)
        summary_rows.append({
            "router": router,
            "residency": res_mode,
            "post_ot_pct": round(m, 2),
            "post_ot_ci95_low": round(lo, 2),
            "post_ot_ci95_high": round(hi, 2),
            "pre_img_pct": round(float(np.mean([r["pre_img_pct"] for r in runs])), 2),
            "switches": round(float(np.mean([r["switches"] for r in runs])), 2),
            "unavail_s": round(float(np.mean([r["unavail_s"] for r in runs])), 2),
            "p95_s": round(float(np.mean([r["p95_s"] for r in runs])), 2),
            "peak_mem_gib": round(float(np.max([r["peak_mem_gib"] for r in runs])), 2),
        })

    da = np.array([r["post_ot_pct"] for r in raw[("Analytic", "Quant-CostAware")]]) - np.array([r["post_ot_pct"] for r in raw[("Analytic", "Fixed")]])
    dd = np.array([r["post_ot_pct"] for r in raw[("DynaOrch", "Quant-CostAware")]]) - np.array([r["post_ot_pct"] for r in raw[("DynaOrch", "Fixed")]])
    inter = dd - da
    dva = np.array([r["post_ot_pct"] for r in raw[("DynaOrch", "Quant-CostAware")]]) - np.array([r["post_ot_pct"] for r in raw[("Analytic", "Quant-CostAware")]])
    cis = {
        "delta_analytic_pp": dict(zip(["mean", "ci95_low", "ci95_high"], [round(x, 2) for x in boot_ci(da)])),
        "delta_dyna_pp": dict(zip(["mean", "ci95_low", "ci95_high"], [round(x, 2) for x in boot_ci(dd)])),
        "interaction_pp": dict(zip(["mean", "ci95_low", "ci95_high"], [round(x, 2) for x in boot_ci(inter)])),
        "dyna_vs_analytic_post_pp": dict(zip(["mean", "ci95_low", "ci95_high"], [round(x, 2) for x in boot_ci(dva)])),
    }
    print("=== REAL QUANT SWAP 2x2 SUMMARY ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("CIs:", json.dumps(cis, indent=2))
    pd.DataFrame(summary_rows).to_csv(OUTDIR / "real_s2_quant_swap.csv", index=False)
    (OUTDIR / "real_s2_quant_swap.json").write_text(json.dumps({"hw": hw_q, "best_eps_mig": best_eps, "rows": summary_rows, "cis": cis}, indent=2))


if __name__ == "__main__":
    main()
