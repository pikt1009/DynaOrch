"""
Section 4.4 Slow Residency Adaptation & Fast-Slow Coordination (Section 3.3 + Section 3.2).
Strictly zero-leakage:
  - Fitting/calibration uses ONLY `fit` text (420 unique) and `train` RSVQA-LR (600 unique).
  - Final evaluation uses ONLY disjoint `check` text (140 unique) and `test` RSVQA-LR (80 unique).
  - Real transition & memory profiles loaded from formal cloud queue evaluation logs.
"""
from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.routing.service_time import estimate_service_s
from visual42_official_prepare import correct as rsvqa_correct
from visual42_test_replay import test_inputs


EVAL_DIR = Path("/root/autodl-tmp/wmsched_formal_cloud_queue_20261109_W3QAPY/evaluation")
INPUTS_PT = "/root/autodl-tmp/WMSched-LLM/artifacts/multinode/full_dispatch_inputs_20261028.pt"
VIS_PAIRS_JSON = Path("/root/autodl-tmp/dynaorch_section42_8gNW0q/visual_profile_pairs.json")
VIS_TEST_PROFILES = Path("/root/autodl-tmp/dynaorch_section42_8gNW0q/visual42_test_profiles.jsonl")


@dataclass
class HardwareProfile:
    load_8b_s: float
    warmup_8b_s: float
    trans_8b_s: float
    load_vl2b_s: float
    warmup_vl2b_s: float
    trans_vl2b_s: float
    gpu_total_mib: float
    mem_8b_mib: float
    mem_vl2b_mib: float
    mem_coexist_idle_mib: float
    mem_coexist_active_mib: float


def load_hardware_profile() -> HardwareProfile:
    tl = json.loads((EVAL_DIR / "text_load.json").read_text())
    vl = json.loads((EVAL_DIR / "vision_load.json").read_text())
    wu = {
        r["model"]: float(r["prepare_s"]) + float(r["generation_s"])
        for r in json.loads((EVAL_DIR / "warmup.json").read_text())
    }
    snaps = json.loads((EVAL_DIR / "snapshots.json").read_text())

    def parse_used(key: str) -> float:
        parts = [p.strip() for p in snaps[key]["gpu"].split(",")]
        return float(parts[3].replace("MiB", "").strip())

    def parse_procs(key: str) -> List[float]:
        lines = [ln.strip() for ln in snaps[key]["processes"].splitlines() if ln.strip()]
        return [float(ln.split(",")[1].strip()) for ln in lines]

    procs_idle = sorted(parse_procs("after_warmup"))
    coexist_idle = parse_used("after_warmup")
    coexist_active = max(parse_used(k) for k in snaps if "gpu" in snaps[k] and "MiB" in snaps[k]["gpu"])

    return HardwareProfile(
        load_8b_s=float(tl["load_s"]),
        warmup_8b_s=wu["text8b"],
        trans_8b_s=float(tl["load_s"]) + wu["text8b"],
        load_vl2b_s=float(vl["load_s"]),
        warmup_vl2b_s=wu["vision2b"],
        trans_vl2b_s=float(vl["load_s"]) + wu["vision2b"],
        gpu_total_mib=float(vl["gpu_total_mib"]),
        mem_8b_mib=float(procs_idle[1]),
        mem_vl2b_mib=float(procs_idle[0]),
        mem_coexist_idle_mib=float(coexist_idle),
        mem_coexist_active_mib=float(coexist_active),
    )


@dataclass
class ReqItem:
    req_idx: int
    request_id: str
    modality: str
    task: str
    arrival_s: float
    deadline_s: float
    true_svc_s: float
    true_qual: float
    est_svc_dyna_s: float
    est_svc_ana_s: float
    est_qual_dyna: float
    est_qual_ana: float
    is_post_drift: bool


def build_pools():
    _, fit, check, _, _ = load("/root/autodl-tmp/WMSched-LLM", INPUTS_PT, "cpu")
    cat = fit["catalog"]
    reg_8b = 3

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
                            "est_sv": float(sv[reg_8b]),
                            "true_svc_s": float(ep["inference_s"][t, reg_8b]),
                            "true_qual": float(ep["quality"][t, reg_8b]),
                        }
        return list(uniq.values())

    text_fit = extract_text(fit)
    text_chk = extract_text(check)
    assert {r["request_id"] for r in text_fit}.isdisjoint({r["request_id"] for r in text_chk})

    task_means, task_quals = {}, {}
    for t in sorted({r["task"] for r in text_fit}):
        sub = [r for r in text_fit if r["task"] == t]
        task_means[t] = float(np.mean([r["true_svc_s"] for r in sub]))
        task_quals[t] = float(np.mean([r["true_qual"] for r in sub]))

    X_fit = np.vstack([r["context"] for r in text_fit])
    y_svc_fit = np.array([r["true_svc_s"] for r in text_fit], dtype=np.float64)
    y_q_fit = np.array([r["true_qual"] for r in text_fit], dtype=np.float64)
    sc = StandardScaler().fit(X_fit)
    svc_ridge = Ridge(alpha=30.0).fit(sc.transform(X_fit), y_svc_fit)
    q_ridge = Ridge(alpha=30.0).fit(sc.transform(X_fit), y_q_fit)

    def annotate_text(rows):
        out = []
        X = sc.transform(np.vstack([r["context"] for r in rows]))
        psvc_r = svc_ridge.predict(X)
        pq_r = q_ridge.predict(X)
        for i, r in enumerate(rows):
            rr = dict(r)
            rr["est_svc_dyna_s"] = float(np.clip(0.55 * r["est_sv"] + 0.45 * psvc_r[i], 0.4, 30.0))
            rr["est_qual_dyna"] = float(np.clip(pq_r[i], 0.05, 0.99))
            rr["est_svc_ana_s"] = task_means[r["task"]]
            rr["est_qual_ana"] = task_quals[r["task"]]
            out.append(rr)
        return out

    text_fit_ann = annotate_text(text_fit)
    text_chk_ann = annotate_text(text_chk)

    vis_pairs = json.loads(VIS_PAIRS_JSON.read_text())
    vis_fit = []
    for row in vis_pairs["train"]:
        q2 = float(rsvqa_correct(row, "2b"))
        s2 = float(row["profiles"]["2b"]["request_s"])
        vis_fit.append({
            "request_id": row["request_id"],
            "task": f"rsvqa_{row['question_type']}",
            "true_svc_s": s2,
            "true_qual": q2,
            "question_type": row["question_type"],
        })
    vis_mean_svc = float(np.mean([r["true_svc_s"] for r in vis_fit]))
    vis_mean_q = float(np.mean([r["true_qual"] for r in vis_fit]))
    for r in vis_fit:
        r["est_svc_dyna_s"] = vis_mean_svc
        r["est_svc_ana_s"] = vis_mean_svc
        r["est_qual_dyna"] = vis_mean_q
        r["est_qual_ana"] = vis_mean_q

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
        row_copy = dict(row)
        row_copy["profiles"] = {"2b": prof}
        vis_chk.append({
            "request_id": rid,
            "task": f"rsvqa_{row['question_type']}",
            "true_svc_s": float(prof["request_s"]),
            "true_qual": float(rsvqa_correct(row_copy, "2b")),
            "est_svc_dyna_s": vis_mean_svc,
            "est_svc_ana_s": vis_mean_svc,
            "est_qual_dyna": vis_mean_q,
            "est_qual_ana": vis_mean_q,
        })

    assert {r["request_id"] for r in vis_fit}.isdisjoint({r["request_id"] for r in vis_chk})
    return text_fit_ann, text_chk_ann, vis_fit, vis_chk


def generate_drift_trace(
    seed: int,
    text_pool: List[dict],
    vis_pool: List[dict],
    t_total: float = 360.0,
    t_drift: float = 150.0,
    rate_text_pre: float = 0.23,
    rate_img_pre: float = 0.12,
    burst_start: float = 48.0,
    burst_end: float = 62.0,
    burst_mult: float = 1.65,
    lull_start: float = 50.0,
    lull_end: float = 58.0,
    deadline_s: float = 30.0,
) -> List[ReqItem]:
    rng = np.random.default_rng(seed)
    events = []

    t = 0.0
    max_text_rate = max(2.0 * rate_text_pre, burst_mult * rate_text_pre)
    while t < t_total:
        t += rng.exponential(1.0 / max_text_rate)
        if t >= t_total:
            break
        if t >= t_drift:
            lam = 2.0 * rate_text_pre
        elif burst_start <= t < burst_end:
            lam = burst_mult * rate_text_pre
        else:
            lam = rate_text_pre
        if rng.random() < lam / max_text_rate:
            events.append((float(t), "text"))

    t = 0.0
    while t < t_drift:
        t += rng.exponential(1.0 / rate_img_pre)
        if t >= t_drift:
            break
        if lull_start <= t < lull_end:
            continue
        events.append((float(t), "image"))

    events.sort(key=lambda x: x[0])
    reqs = []
    for idx, (arr_s, mod) in enumerate(events):
        src = text_pool[int(rng.integers(0, len(text_pool)))] if mod == "text" else vis_pool[int(rng.integers(0, len(vis_pool)))]
        reqs.append(
            ReqItem(
                req_idx=idx,
                request_id=src["request_id"],
                modality=mod,
                task=src["task"],
                arrival_s=arr_s,
                deadline_s=arr_s + deadline_s,
                true_svc_s=src["true_svc_s"],
                true_qual=src["true_qual"],
                est_svc_dyna_s=src["est_svc_dyna_s"],
                est_svc_ana_s=src["est_svc_ana_s"],
                est_qual_dyna=src["est_qual_dyna"],
                est_qual_ana=src["est_qual_ana"],
                is_post_drift=(arr_s >= t_drift),
            )
        )
    return reqs


@dataclass
class SimParams:
    deadline_s: float = 30.0
    w_L: float = 0.03
    delta_dl: float = 0.20
    lam0: float = 0.25
    eta_lam: float = 0.03
    eta_cvar: float = 0.45
    l_tail: float = 30.0
    beta_b: float = 0.97
    H: int = 4
    N: int = 32
    T_s: float = 60.0
    N_s: int = 16
    window_s: float = 10.0
    cooldown_s: float = 45.0
    c_mig: float = 0.25
    drift_consec: int = 1
    q_thresh: int = 3
    eps_mig: float = 0.0


def simulate_trace(
    reqs: List[ReqItem],
    fit_text_pool: List[dict],
    hw: HardwareProfile,
    fast_router: str,
    slow_policy: str,
    params: SimParams,
    seed: int,
    t_total: float = 360.0,
    t_drift: float = 150.0,
) -> Dict:
    n_req = len(reqs)
    dev1_model = "vl2b"
    dev1_staging: Optional[str] = None
    staging_ready_t: Optional[float] = None
    last_switch_t: float = -1e9

    dev_true_busy = [0.0, 0.0]
    dev_queues: List[List[Tuple[int, float, float, float, float]]] = [[], []]

    bias_shared = 0.0
    lam_dual = params.lam0
    fb_heap: List[Tuple[float, int, float, float, int]] = []

    outcomes: List[Optional[Dict]] = [None] * n_req
    waiting_vision: List[int] = []
    switches = 0
    unavail_s = 0.0
    peak_mem_mib = 0.0
    had_staging = False
    consec_drift_wins = 0

    fit_svcs = np.array([r["est_svc_dyna_s"] for r in fit_text_pool], dtype=np.float64)
    fit_quals = np.array([r["est_qual_dyna"] for r in fit_text_pool], dtype=np.float64)
    fit_ana_svcs = np.array([r["est_svc_ana_s"] for r in fit_text_pool], dtype=np.float64)
    fit_ana_quals = np.array([r["est_qual_ana"] for r in fit_text_pool], dtype=np.float64)

    def advance_feedback(now: float) -> None:
        nonlocal lam_dual, bias_shared
        window_v = []
        while fb_heap and fb_heap[0][0] <= now + 1e-12:
            _, d, t_svc, r_pred, viol = heapq.heappop(fb_heap)
            bias_shared = params.beta_b * bias_shared + (1.0 - params.beta_b) * (t_svc - r_pred)
            window_v.append(viol)
        if window_v:
            lam_dual = max(0.0, lam_dual + params.eta_lam * (float(np.mean(window_v)) - params.delta_dl))
        for d in (0, 1):
            dev_queues[d] = [item for item in dev_queues[d] if item[2] > now + 1e-12]

    def causal_wait_est(d: int, now: float, router_kind: str) -> float:
        q = dev_queues[d]
        if not q:
            return 0.0
        est_t = q[0][1]
        for _, st, _, sv_a, sv_d in q:
            pred_s = sv_a if router_kind == "analytic" else max(0.25, sv_d + bias_shared)
            est_t = max(est_t, st) + pred_s
        return max(0.0, est_t - now)

    def admit_request(req: ReqItem, d: int, now: float) -> None:
        start_t = max(now, dev_true_busy[d])
        end_t = start_t + req.true_svc_s
        dev_true_busy[d] = end_t
        dev_queues[d].append((req.req_idx, start_t, end_t, req.est_svc_ana_s, req.est_svc_dyna_s))
        viol = 1 if end_t > req.deadline_s else 0
        raw_p = req.est_svc_ana_s if fast_router == "analytic" else req.est_svc_dyna_s
        heapq.heappush(fb_heap, (end_t, d, req.true_svc_s, raw_p, viol))
        outcomes[req.req_idx] = {
            "arrival_s": req.arrival_s,
            "deadline_s": req.deadline_s,
            "end_s": end_t,
            "lat_s": end_t - req.arrival_s,
            "true_qual": req.true_qual,
            "on_time_ok": 1.0 if (end_t <= req.deadline_s and req.true_qual >= 0.5) else 0.0,
            "viol": viol,
            "is_post_drift": req.is_post_drift,
            "modality": req.modality,
            "dev": d,
        }

    def fast_rollout_pick(req: ReqItem, now: float, eligible: List[int], rec_t: List[float]) -> int:
        if len(eligible) == 1:
            return eligible[0]
        if fast_router == "analytic":
            w0 = causal_wait_est(0, now, "analytic") + req.est_svc_ana_s
            w1 = causal_wait_est(1, now, "analytic") + req.est_svc_ana_s
            return 0 if w0 <= w1 else 1

        w0 = causal_wait_est(0, now, "dynaorch")
        w1 = causal_wait_est(1, now, "dynaorch")
        w_init = np.array([w0, w1], dtype=np.float64)
        s_req = max(0.25, req.est_svc_dyna_s + bias_shared)
        gap_est = float(np.clip(np.mean(np.diff(rec_t[-8:])), 1.0, 10.0)) if len(rec_t) >= 4 else 4.0

        prng = np.random.default_rng(seed * 100000 + req.req_idx)
        N, H = params.N, params.H
        u_half = prng.uniform(0.02, 0.98, size=(N // 2, H - 1))
        fut_gaps = -gap_est * np.log(np.vstack([u_half, 1.0 - u_half]))
        f_idx = prng.integers(0, len(fit_svcs), size=(N, H - 1))
        fut_svcs = np.maximum(0.25, fit_svcs[f_idx] + bias_shared)
        fut_quals = fit_quals[f_idx]

        best_d, best_G = eligible[0], -1e18
        for cand_d in eligible:
            waits = np.tile(w_init, (N, 1))
            lats = np.zeros((N, H), dtype=np.float64)
            quals = np.zeros((N, H), dtype=np.float64)

            lats[:, 0] = waits[:, cand_d] + s_req
            waits[:, cand_d] = lats[:, 0]
            quals[:, 0] = req.est_qual_dyna

            for h in range(H - 1):
                waits = np.maximum(0.0, waits - fut_gaps[:, h : h + 1])
                c0 = waits[:, 0] + fut_svcs[:, h]
                c1 = waits[:, 1] + fut_svcs[:, h]
                pick1 = c1 < c0
                lats[:, h + 1] = np.where(pick1, c1, c0)
                waits[:, 0] = np.where(pick1, waits[:, 0], c0)
                waits[:, 1] = np.where(pick1, c1, waits[:, 1])
                quals[:, h + 1] = fut_quals[:, h]

            viols = (lats > params.deadline_s).astype(np.float64)
            excess = np.maximum(0.0, lats - params.deadline_s) / params.deadline_s
            u = quals - params.w_L * lats - 0.50 * viols - 0.50 * excess
            sorted_l = np.sort(lats.ravel())
            k95 = max(1, int(math.ceil(0.05 * len(sorted_l))))
            cvar = float(np.mean(sorted_l[-k95:]))
            G = (
                float(np.mean(u))
                - lam_dual * max(0.0, float(np.mean(viols)) - params.delta_dl)
                - params.eta_cvar * max(0.0, (cvar - params.l_tail) / params.l_tail)
            )
            if G > best_G:
                best_G, best_d = G, cand_d
        return best_d

    def slow_forecast_residency_value(
        now: float,
        recent_text_rate: float,
        recent_img_rate: float,
        cand_model1: str,
        staged_delay_s: float,
        current_waits: List[float],
    ) -> Tuple[float, int]:
        T_s, N_s = params.T_s, params.N_s
        r_t = max(0.03, recent_text_rate)
        vals = []
        for b in range(N_s):
            br = np.random.default_rng(seed * 10000 + int(round(now)) * 31 + b)
            cohort = []
            tt = 0.0
            while tt < T_s:
                tt += float(br.exponential(1.0 / r_t))
                if tt < T_s:
                    cohort.append((tt, "text", int(br.integers(0, len(fit_svcs)))))
            if recent_img_rate > 1e-4:
                ti = 0.0
                while ti < T_s:
                    ti += float(br.exponential(1.0 / recent_img_rate))
                    if ti < T_s:
                        cohort.append((ti, "image", -1))
            cohort.sort(key=lambda x: x[0])
            if not cohort:
                vals.append(0.0)
                continue

            d0_busy, d1_busy = current_waits[0], current_waits[1]
            u_sum, v_sum = 0.0, 0.0
            for arr_rel, mod, idx in cohort:
                m1_now = dev1_model if arr_rel < staged_delay_s else cand_model1
                if mod == "image":
                    if m1_now == "vl2b":
                        en = max(arr_rel, d1_busy) + 0.12
                        d1_busy = en
                        lat = en - arr_rel
                        viol = 1.0 if lat > params.deadline_s else 0.0
                        u_sum += 0.67 - params.w_L * lat - 0.50 * viol
                        v_sum += viol
                    else:
                        u_sum += -params.w_L * (params.deadline_s + 5.0) - 0.50
                        v_sum += 1.0
                else:
                    svc = fit_ana_svcs[idx] if fast_router == "analytic" else max(0.25, fit_svcs[idx] + bias_shared)
                    qv = fit_ana_quals[idx] if fast_router == "analytic" else fit_quals[idx]
                    if m1_now == "8b":
                        c0 = max(arr_rel, d0_busy) + svc
                        c1 = max(arr_rel, d1_busy) + svc
                        if c1 < c0:
                            d1_busy = c1
                            lat = c1 - arr_rel
                        else:
                            d0_busy = c0
                            lat = c0 - arr_rel
                    else:
                        c0 = max(arr_rel, d0_busy) + svc
                        d0_busy = c0
                        lat = c0 - arr_rel
                    viol = 1.0 if lat > params.deadline_s else 0.0
                    u_sum += qv - params.w_L * lat - 0.50 * viol
                    v_sum += viol
            n_c = len(cohort)
            vals.append((u_sum / n_c) - lam_dual * max(0.0, (v_sum / n_c) - params.delta_dl))
        return float(np.mean(vals)), int(max(1, round((r_t + recent_img_rate) * T_s)))

    next_win_t = params.window_s
    req_ptr = 0
    recent_arrivals_text: List[float] = []
    recent_arrivals_img: List[float] = []

    while req_ptr < n_req or dev1_staging is not None or waiting_vision:
        t_next_req = reqs[req_ptr].arrival_s if req_ptr < n_req else 1e18
        t_next_win = next_win_t if next_win_t <= t_total else 1e18
        t_next_stage = staging_ready_t if staging_ready_t is not None else 1e18
        now = min(t_next_req, t_next_win, t_next_stage)
        if now >= 1e17:
            break

        advance_feedback(now)

        if staging_ready_t is not None and abs(now - staging_ready_t) <= 1e-9:
            dev1_model = dev1_staging
            dev1_staging = None
            staging_ready_t = None
            switches += 1
            last_switch_t = now
            if dev1_model == "vl2b" and waiting_vision:
                for vr_idx in waiting_vision:
                    admit_request(reqs[vr_idx], 1, now)
                waiting_vision.clear()
            continue

        if req_ptr < n_req and abs(now - t_next_req) <= 1e-9:
            req = reqs[req_ptr]
            req_ptr += 1
            if req.modality == "text":
                recent_arrivals_text.append(now)
                elig = [0] + ([1] if dev1_model == "8b" else [])
                admit_request(req, fast_rollout_pick(req, now, elig, recent_arrivals_text), now)
            else:
                recent_arrivals_img.append(now)
                if dev1_model == "vl2b":
                    admit_request(req, 1, now)
                else:
                    waiting_vision.append(req.req_idx)
            continue

        if abs(now - t_next_win) <= 1e-9:
            next_win_t += params.window_s
            if slow_policy == "fixed" or dev1_staging is not None:
                continue
            if (now - last_switch_t) < params.cooldown_s:
                continue

            t_cut = max(0.0, now - 15.0)
            eff = min(now, 15.0) if now > 1e-3 else 15.0
            rt = sum(1 for ts in recent_arrivals_text if ts >= t_cut) / eff
            ri = sum(1 for ts in recent_arrivals_img if ts >= t_cut) / eff

            w_d0 = causal_wait_est(0, now, fast_router)
            w_d1 = causal_wait_est(1, now, fast_router)
            q_d0_len = len(dev_queues[0])

            def begin_staging(target_model: str) -> bool:
                nonlocal dev1_staging, staging_ready_t, unavail_s, peak_mem_mib, had_staging
                stag_mib = hw.mem_coexist_active_mib if len(dev_queues[1]) > 0 else hw.mem_coexist_idle_mib
                if stag_mib > hw.gpu_total_mib:
                    return False
                had_staging = True
                peak_mem_mib = max(peak_mem_mib, stag_mib)
                t_trans = hw.trans_8b_s if target_model == "8b" else hw.trans_vl2b_s
                unavail_s += t_trans
                dev1_staging = target_model
                staging_ready_t = now + t_trans
                return True

            if slow_policy == "queue_threshold":
                if dev1_model == "vl2b" and q_d0_len >= params.q_thresh:
                    begin_staging("8b")
                elif dev1_model == "8b" and len(waiting_vision) >= 1:
                    begin_staging("vl2b")
            elif slow_policy in ("no_hysteresis", "full_cost_aware"):
                eps = 0.0 if slow_policy == "no_hysteresis" else params.eps_mig
                drift_detected = (dev1_model == "vl2b" and (rt * 3.8 > 0.98 or w_d0 > 8.0)) or (
                    dev1_model == "8b" and (len(waiting_vision) > 0 or ri > 0.04)
                )
                consec_drift_wins = (consec_drift_wins + 1) if drift_detected else 0
                if consec_drift_wins < params.drift_consec:
                    continue

                cand_model = "8b" if dev1_model == "vl2b" else "vl2b"
                t_trans = hw.trans_8b_s if cand_model == "8b" else hw.trans_vl2b_s
                v_curr, n_s = slow_forecast_residency_value(now, rt, ri, dev1_model, 0.0, [w_d0, w_d1])
                v_imm, _ = slow_forecast_residency_value(now, rt, ri, cand_model, 0.0, [w_d0, w_d1])
                v_stg, _ = slow_forecast_residency_value(now, rt, ri, cand_model, t_trans, [w_d0, w_d1])
                d_tr = n_s * (v_imm - v_stg)
                omega = n_s * (v_imm - v_curr) - (params.c_mig + d_tr)
                if omega > eps:
                    begin_staging(cand_model)
                    consec_drift_wins = 0

    for vr_idx in waiting_vision:
        req = reqs[vr_idx]
        outcomes[vr_idx] = {
            "arrival_s": req.arrival_s,
            "deadline_s": req.deadline_s,
            "end_s": t_total + params.deadline_s,
            "lat_s": t_total + params.deadline_s - req.arrival_s,
            "true_qual": req.true_qual,
            "on_time_ok": 0.0,
            "viol": 1,
            "is_post_drift": req.is_post_drift,
            "modality": req.modality,
            "dev": -1,
        }

    done = [o for o in outcomes if o is not None]
    post = [o for o in done if o["is_post_drift"]]
    pre_img = [o for o in done if (not o["is_post_drift"]) and o["modality"] == "image"]
    pre_txt = [o for o in done if (not o["is_post_drift"]) and o["modality"] == "text"]

    bins = np.arange(0.0, t_total, 15.0)
    bin_ot = []
    for b0 in bins:
        sub = [o["on_time_ok"] for o in done if b0 <= o["arrival_s"] < b0 + 15.0]
        bin_ot.append(100.0 * float(np.mean(sub)) if sub else np.nan)

    return {
        "post_ot_pct": 100.0 * float(np.mean([o["on_time_ok"] for o in post])) if post else 0.0,
        "pre_img_ot_pct": 100.0 * float(np.mean([o["on_time_ok"] for o in pre_img])) if pre_img else 0.0,
        "pre_txt_ot_pct": 100.0 * float(np.mean([o["on_time_ok"] for o in pre_txt])) if pre_txt else 0.0,
        "switches": int(switches),
        "unavail_s": float(unavail_s),
        "peak_mem_gib": (peak_mem_mib / 1024.0) if had_staging else None,
        "post_count": len(post),
        "pre_img_count": len(pre_img),
        "bin_ot": bin_ot,
        "final_bias_shared_s": float(bias_shared),
        "final_lam": float(lam_dual),
    }
