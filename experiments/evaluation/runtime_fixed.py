"""
Section 4.5B/C/D CPU Suite + 95% Bootstrap CIs for Sections 4.2, 4.3, and 4.5.
Strictly zero data leakage: all runs use locked FIT predictors/proposers on disjoint CHECK (n=413, D=15s),
plus the 3-seed residual audit validation_predictions (n=4608 x 3 seeds).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.multinode.session import MultiNodeSession

from matched_text import summary, target
from online_lp_adapted import fit_quality
from paper_controls import queue_aware
from run_text_dynaorch_s32 import compute_fit_calibration, _fit_grpo_direct, score_candidates_s32
from run_section43_ablations import run_variant


ROOT = Path("/root/autodl-tmp/WMSched-LLM")
SEC_OLD = Path("/root/autodl-tmp/dynaorch_section42_8gNW0q")
SEC_V2 = Path("/root/autodl-tmp/dynaorch_section42_v2")
OUTDIR = Path(__file__).resolve().parent / "runtime"
AUDIT_DIR = ROOT / "artifacts/multinode/residual_cpu_audit_20261016"


def boot_ci(vals: np.ndarray, fn=np.mean, n_boot: int = 4000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = vals[idx]
    if fn is np.mean:
        stats = np.mean(samples, axis=1)
        est = float(np.mean(vals))
    else:
        stats = np.array([fn(row) for row in samples], dtype=np.float64)
        est = float(fn(vals))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return est, float(lo), float(hi)


def boot_p95(arr: np.ndarray) -> float:
    s = np.sort(arr)
    k = max(0, min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1))
    return float(s[k])


def export_section42_load_ci(check: dict) -> None:
    ep_load = {i: float(ep["offered_load"]) for i, ep in enumerate(check["episodes"]["train"])}
    methods = [
        ("Least-loaded", SEC_OLD / "least_loaded_wait.parquet"),
        ("Analytic queue-aware", SEC_OLD / "analytic_quality_queue.parquet"),
        ("IRT-Router", SEC_OLD / "irt_router_local.parquet"),
        ("MixLLM", SEC_OLD / "mixllm_supervised_local.parquet"),
        ("BEST-Route", SEC_OLD / "best_route_adapted.parquet"),
        ("Online LP (adapted)", SEC_OLD / "online_lp_adapted.parquet"),
        ("DynaOrch fast path", SEC_V2 / "dynaorch_s32_text.parquet"),
    ]
    rows = []
    for mname, path in methods:
        df = pd.read_parquet(path)
        df["rho"] = df["episode"].map(ep_load)
        for rho in (0.6, 0.9, 1.2):
            sub = df[df["rho"] == rho]
            ot_arr = 100.0 * sub["joint_satisfied"].to_numpy(dtype=np.float64)
            lat_arr = sub["latency_s"].to_numpy(dtype=np.float64)
            ot_m, ot_lo, ot_hi = boot_ci(ot_arr, np.mean, n_boot=4000, seed=100 + int(rho * 10))
            p95_m, p95_lo, p95_hi = boot_ci(lat_arr, boot_p95, n_boot=2000, seed=200 + int(rho * 10))
            rows.append({
                "method": mname,
                "rho": rho,
                "n": len(sub),
                "ot_pct": round(ot_m, 4),
                "ot_ci95_low": round(ot_lo, 4),
                "ot_ci95_high": round(ot_hi, 4),
                "p95_s": round(p95_m, 4),
                "p95_ci95_low": round(p95_lo, 4),
                "p95_ci95_high": round(p95_hi, 4),
            })
    pd.DataFrame(rows).to_csv(OUTDIR / "DynaOrch_4_2_Load_CI95.csv", index=False, quoting=csv.QUOTE_ALL)
    print("[EXPORT] Saved DynaOrch_4_2_Load_CI95.csv", len(rows), "rows", flush=True)


def export_section43_ablation_ci() -> None:
    ab_dir = SEC_V2 / "ablation_outputs"
    ab_sum = json.loads((ab_dir / "ablation_summary.json").read_text())
    dfs = {r["variant"]: pd.read_parquet(ab_dir / f"{r['variant'].lower().replace('-', '_')}.parquet") for r in ab_sum}
    rows = []
    for r in ab_sum:
        v = r["variant"]
        ctrl = r["control"]
        df_v = dfs[v]
        ot_v = 100.0 * df_v["joint_satisfied"].to_numpy(dtype=np.float64)
        dms = df_v["decision_ms"].to_numpy(dtype=np.float64)
        dms_m, dms_lo, dms_hi = boot_ci(dms, np.mean, n_boot=3000, seed=300)
        if ctrl == "N/A":
            d_m, d_lo, d_hi = None, None, None
        else:
            ot_c = 100.0 * dfs[ctrl]["joint_satisfied"].to_numpy(dtype=np.float64)
            diff = ot_v - ot_c
            d_m, d_lo, d_hi = boot_ci(diff, np.mean, n_boot=4000, seed=400)
        rows.append({
            "variant": v,
            "control": ctrl,
            "on_time_correct_pct": round(float(r["on_time_correct_pct"]), 4),
            "delta_pp": round(d_m, 4) if d_m is not None else np.nan,
            "delta_ci95_low": round(d_lo, 4) if d_lo is not None else np.nan,
            "delta_ci95_high": round(d_hi, 4) if d_hi is not None else np.nan,
            "p95_s": round(float(r["p95_s"]), 4),
            "cvar95_s": round(float(r["cvar95_s"]), 4),
            "deadline_violation_pct": round(float(r["deadline_violation_pct"]), 4),
            "mean_decision_ms": round(dms_m, 4),
            "decision_ms_ci95_low": round(dms_lo, 4),
            "decision_ms_ci95_high": round(dms_hi, 4),
        })
    pd.DataFrame(rows).to_csv(OUTDIR / "DynaOrch_4_3_Ablation_CI95.csv", index=False, quoting=csv.QUOTE_ALL)
    print("[EXPORT] Saved DynaOrch_4_3_Ablation_CI95.csv", len(rows), "rows", flush=True)


def is_link_up(t_rel: float, cond: str, ep_id: int) -> bool:
    if cond == "Stable":
        return True
    if cond == "Periodic":
        # 30s contact ON, 20s blackout OFF (period 50s)
        return (t_rel % 50.0) < 30.0
    if cond == "Short interruption":
        # Unscheduled 8s blackout mid-episode
        start = 8.0 + 18.0 * (((ep_id * 37 + 13) % 100) / 100.0)
        return not (start <= t_rel < start + 8.0)
    raise ValueError(cond)


def first_drop_between(t_start_rel: float, t_end_rel: float, cond: str, ep_id: int) -> float | None:
    """Return earliest link blackout onset inside (t_start_rel, t_end_rel], or None."""
    if cond == "Stable":
        return None
    if cond == "Periodic":
        k = int(math.floor(t_start_rel / 50.0))
        while True:
            off_t = 50.0 * k + 30.0
            if off_t > t_end_rel + 1e-12:
                return None
            if off_t > t_start_rel + 1e-12:
                return off_t
            k += 1
    if cond == "Short interruption":
        start = 8.0 + 18.0 * (((ep_id * 37 + 13) % 100) / 100.0)
        if t_start_rel < start <= t_end_rel:
            return start
        return None
    raise ValueError(cond)


def run_link_experiment(check, pred_bundle, normalizer, calib, actor, regs_fit, base_cfg, node_of, reg_of, indices):
    ana_choose = queue_aware(regs_fit, indices)
    svc_mult_local = float(check["nodes"][0]["service_multiplier"])
    results = []

    for cond in ("Stable", "Periodic", "Short interruption"):
        for rname in ("Analytic", "DynaOrch"):
            cfg = dict(base_cfg)
            rows = []
            for ep_id, ep in enumerate(check["episodes"]["train"]):
                gen = torch.Generator().manual_seed(2026 + ep_id)
                sess = MultiNodeSession(ep, check["catalog"], check["nodes"], check["config"])
                pred = pred_bundle.fork()
                bias_lat = calib["rssm_b0"].clone()
                lam_dl = float(cfg["lam0"])
                pending = []
                t0_ep = float(ep["arrivals"][0])

                while not sess.env.done:
                    t = sess.env.cursor
                    now_s = float(ep["arrivals"][t])
                    t_rel = now_s - t0_ep

                    still, viols = [], []
                    for fin_s, a_old, pl, ol, dl_old in pending:
                        if fin_s <= now_s:
                            bias_lat[a_old] = cfg["beta_b"] * bias_lat[a_old] + (1.0 - cfg["beta_b"]) * (ol - pl)
                            viols.append(1.0 if ol > dl_old else 0.0)
                        else:
                            still.append((fin_s, a_old, pl, ol, dl_old))
                    pending = still
                    if viols:
                        lam_dl = max(0.0, min(2.0, lam_dl + cfg["eta_lam"] * (sum(viols) / len(viols) - cfg["delta_dl"])))

                    sess.begin_decision(enable_probe=True)
                    allowed = sess.mask()
                    legal = [a for a in range(4) if allowed[a]]
                    # Causal link mask: remove cloud Node 1 (action 3) if ground link is currently OFF
                    if not is_link_up(t_rel, cond, ep_id):
                        legal = [a for a in legal if a != 3]

                    f = pred.predict(sess)
                    est = sess.env.estimates()
                    deadline = float(ep["context"][t, 9])

                    if not legal:
                        act = 4
                        l_raw = torch.zeros(4)
                    elif rname == "Analytic":
                        key = (ep["datasets"][t], ep["request_ids"][t])
                        act = int(ana_choose(sess, legal, key))
                        l_raw = torch.zeros(4)
                    else:
                        if len(legal) > 3:
                            feat = policy_features(sess.state(), f, normalizer, method="rssm").reshape(1, -1)
                            m_vec = torch.zeros(1, len(check["actions"]), dtype=torch.float32)
                            for a in legal:
                                m_vec[0, a] = 1.0
                            with torch.no_grad():
                                top_idx, _ = actor.select_top_k(feat, m_vec, k=3)
                            cand = [int(a) for a in top_idx[0].tolist() if int(a) in legal]
                        else:
                            cand = legal
                        scores, l_raw = score_candidates_s32(
                            sess, f, cand, deadline, bias_lat, lam_dl, calib, node_of, reg_of, gen,
                            H=cfg["H"], N=cfg["N"], w_L=cfg["w_L"], q_bonus=cfg["q_bonus"],
                            eta=cfg["eta"], delta_dl=cfg["delta_dl"], future_w=cfg["future_w"],
                            s_rssm_w=cfg["s_rssm_w"], temp_ot=cfg["temp_ot"],
                            l_tail_mult=cfg["l_tail_mult"], res_scale=cfg["res_scale"],
                        )
                        act = int(cand[int(scores[cand].argmax())])

                    # Record local wait prior to step for potential bounded fallback
                    local_wait_s = float(sess.env.node_state(0)[1])
                    row = sess.step(act)
                    pred.commit(act, sess.feedback())

                    fb = False
                    eff_lat = float(row["latency_s"])
                    eff_qual = float(row["quality"])
                    if act == 3:
                        arr_rel = float(row["arrival_s"]) - t0_ep
                        fin_rel = float(row["finish_s"]) - t0_ep
                        t_drop = first_drop_between(arr_rel, fin_rel, cond, ep_id)
                        if t_drop is not None:
                            fb = True
                            elapsed_to_drop = t_drop - arr_rel
                            rem_local_wait = max(0.0, local_wait_s - elapsed_to_drop)
                            local_4b_svc = float(ep["inference_s"][t, 2]) * svc_mult_local
                            eff_lat = elapsed_to_drop + rem_local_wait + local_4b_svc
                            eff_qual = float(ep["quality"][t, 2])

                    eff_dl = float(row["deadline_s"])
                    eff_ot = 1.0 if (eff_qual >= 0.5 and eff_lat <= eff_dl and (not bool(row["rejected"]))) else 0.0
                    eff_dv = 1.0 if (eff_lat > eff_dl or bool(row["rejected"])) else 0.0
                    if act < 4:
                        pending.append((float(row["finish_s"]), act, float(l_raw[act]), eff_lat, deadline))
                    rows.append({"oc": eff_ot, "dv": eff_dv, "fb": 1.0 if fb else 0.0, "lat": eff_lat})
                sess.env.drain()

            df_r = pd.DataFrame(rows)
            oc_m, oc_lo, oc_hi = boot_ci(100.0 * df_r["oc"].to_numpy(), np.mean, 4000, 500)
            dv_m, dv_lo, dv_hi = boot_ci(100.0 * df_r["dv"].to_numpy(), np.mean, 4000, 501)
            fb_m, fb_lo, fb_hi = boot_ci(100.0 * df_r["fb"].to_numpy(), np.mean, 4000, 502)
            results.append({
                "link_condition": cond,
                "router": rname,
                "n": len(df_r),
                "oc_pct": round(oc_m, 2),
                "oc_ci95_low": round(oc_lo, 2),
                "oc_ci95_high": round(oc_hi, 2),
                "dv_pct": round(dv_m, 2),
                "dv_ci95_low": round(dv_lo, 2),
                "dv_ci95_high": round(dv_hi, 2),
                "fb_pct": round(fb_m, 2),
                "fb_ci95_low": round(fb_lo, 2),
                "fb_ci95_high": round(fb_hi, 2),
            })
            print(f"[LINK] {cond:18s} | {rname:8s} | OC={oc_m:.2f}% [{oc_lo:.2f},{oc_hi:.2f}] | DV={dv_m:.2f}% | FB={fb_m:.2f}%", flush=True)

    df_link = pd.DataFrame(results)
    # Sanity check Stable matches Table 1
    st_ana = df_link[(df_link.link_condition == "Stable") & (df_link.router == "Analytic")].iloc[0]
    st_dyn = df_link[(df_link.link_condition == "Stable") & (df_link.router == "DynaOrch")].iloc[0]
    assert abs(st_ana["oc_pct"] - 70.94) < 0.02 and st_ana["fb_pct"] == 0.0, st_ana
    assert abs(st_dyn["oc_pct"] - 74.33) < 0.02 and st_dyn["fb_pct"] == 0.0, st_dyn
    df_link.to_csv(OUTDIR / "DynaOrch_4_5_Table6_Link.csv", index=False, quoting=csv.QUOTE_ALL)
    return df_link


def run_predictor_diagnostics(check, pred_bundle, normalizer, actor, calib, regs_fit, node_of, reg_of):
    # 1. Held-out CHECK cohort (n=413) matched comparison: DynaOrch RSSM vs Analytic
    cfg_meta = json.loads((SEC_V2 / "text_s32_metadata.json").read_text())["selected_config"]
    obs_rows = []
    for ep_id, ep in enumerate(check["episodes"]["train"]):
        sess = MultiNodeSession(ep, check["catalog"], check["nodes"], check["config"])
        pred = pred_bundle.fork()
        gen = torch.Generator().manual_seed(2026 + ep_id)
        bias_lat = calib["rssm_b0"].clone()
        lam_dl = float(cfg_meta["lam0"])
        pending = []
        while not sess.env.done:
            t = sess.env.cursor
            now_s = float(ep["arrivals"][t])
            still, viols = [], []
            for fin_s, a_old, pl, ol, dl_old in pending:
                if fin_s <= now_s:
                    bias_lat[a_old] = cfg_meta["beta_b"] * bias_lat[a_old] + (1.0 - cfg_meta["beta_b"]) * (ol - pl)
                    viols.append(1.0 if ol > dl_old else 0.0)
                else:
                    still.append((fin_s, a_old, pl, ol, dl_old))
            pending = still
            if viols:
                lam_dl = max(0.0, min(2.0, lam_dl + cfg_meta["eta_lam"] * (sum(viols) / len(viols) - cfg_meta["delta_dl"])))

            sess.begin_decision(enable_probe=True)
            allowed = sess.mask()
            legal = [a for a in range(4) if allowed[a]]
            f = pred.predict(sess)
            est = sess.env.estimates()
            deadline = float(ep["context"][t, 9])
            if len(legal) > 3:
                feat = policy_features(sess.state(), f, normalizer, method="rssm").reshape(1, -1)
                m_vec = torch.zeros(1, len(check["actions"]), dtype=torch.float32)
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
                    H=cfg_meta["H"], N=cfg_meta["N"], w_L=cfg_meta["w_L"], q_bonus=cfg_meta["q_bonus"],
                    eta=cfg_meta["eta"], delta_dl=cfg_meta["delta_dl"], future_w=cfg_meta["future_w"],
                    s_rssm_w=cfg_meta["s_rssm_w"], temp_ot=cfg_meta["temp_ot"],
                    l_tail_mult=cfg_meta["l_tail_mult"], res_scale=cfg_meta["res_scale"],
                )
                act = int(cand[int(scores[cand].argmax())])
            else:
                act = 4
            task = ep["datasets"][t]
            mean, scale, weights, offset = regs_fit[task]
            q_ana_arr = expit(np.r_[1, (ep["context"][t, 7:9].numpy() - mean) / scale] @ weights + offset)

            row = sess.step(act)
            pred.commit(act, sess.feedback())
            if act < 4:
                est_a = float(est.get((node_of[act], reg_of[act]), float(f["latency_s"][act])))
                pred_rssm = (1.0 - cfg_meta["s_rssm_w"]) * est_a + cfg_meta["s_rssm_w"] * (float(f["latency_s"][act]) + float(bias_lat[act]))
                q_rssm = float(f["quality_prob"][act])
                q_ana = float(q_ana_arr[act])
                v_score_rssm = float(expit((pred_rssm - deadline) / 1.5))
                v_score_ana = float(expit((est_a - deadline) / 1.5))
                true_l = float(row["latency_s"])
                true_q = float(row["quality"])
                pending.append((float(row["finish_s"]), act, float(l_raw[act]), true_l, deadline))
                obs_rows.append({
                    "true_l": true_l,
                    "true_q": true_q,
                    "true_viol": 1 if true_l > deadline else 0,
                    "pred_rssm": pred_rssm,
                    "pred_ana": est_a,
                    "q_rssm": q_rssm,
                    "q_ana": q_ana,
                    "v_rssm": v_score_rssm,
                    "v_ana": v_score_ana,
                })
        sess.env.drain()

    df_obs = pd.DataFrame(obs_rows)
    diag_rows = []
    for name, p_col, q_col, v_col in [
        ("CHECK: RSSM (world model)", "pred_rssm", "q_rssm", "v_rssm"),
        ("CHECK: Analytic predictor", "pred_ana", "q_ana", "v_ana"),
    ]:
        ae = np.abs(df_obs[p_col].to_numpy() - df_obs["true_l"].to_numpy())
        bs = (df_obs[q_col].to_numpy() - df_obs["true_q"].to_numpy()) ** 2
        mae_m, mae_lo, mae_hi = boot_ci(ae, np.mean, 4000, 601)
        br_m, br_lo, br_hi = boot_ci(bs, np.mean, 4000, 602)
        yt = df_obs["true_viol"].to_numpy()
        vs = df_obs[v_col].to_numpy()
        auc_m, auc_lo, auc_hi = boot_ci(np.arange(len(yt)), lambda ix: roc_auc_score(yt[ix], vs[ix]), 2000, 603)
        diag_rows.append({
            "cohort": "check_n413",
            "predictor": name.replace("CHECK: ", ""),
            "params": 38407 if "RSSM" in name else 0,
            "n_obs": len(df_obs),
            "latency_mae_s": round(mae_m, 4),
            "mae_ci95_low": round(mae_lo, 4),
            "mae_ci95_high": round(mae_hi, 4),
            "quality_brier": round(br_m, 4),
            "brier_ci95_low": round(br_lo, 4),
            "brier_ci95_high": round(br_hi, 4),
            "violation_roc_auc": round(auc_m, 4),
            "auc_ci95_low": round(auc_lo, 4),
            "auc_ci95_high": round(auc_hi, 4),
        })

    # 2. 3-seed CPU Audit (n=4608 x 3 seeds = 13824 observations)
    audit_sum = json.loads((AUDIT_DIR / "summary.json").read_text())
    param_map = {r["kind"]: int(r["parameter_count"]) for r in audit_sum["rows"]}
    label_map = {
        "rssm": "RSSM (38.4k)",
        "mlp_capacity": "MLP-matched (38.4k)",
        "mlp": "MLP-compact (3.7k)",
        "rssm_reset": "RSSM-reset (38.4k)",
    }
    for kind in ("rssm", "mlp_capacity", "mlp", "rssm_reset"):
        dfs_k = []
        for sd in (2026, 2027, 2028):
            dfs_k.append(pd.read_parquet(AUDIT_DIR / f"{kind}_seed{sd}_frozen" / "validation_predictions.parquet"))
        df_k = pd.concat(dfs_k, ignore_index=True)
        ae = np.abs(df_k["latency_s"].to_numpy() - df_k["truth_latency_s"].to_numpy())
        bs = (df_k["quality_prob"].to_numpy() - df_k["truth_quality"].to_numpy()) ** 2
        yt = (df_k["truth_latency_s"].to_numpy() > 15.0).astype(int)
        vs = df_k["constraint_prob"].to_numpy()
        mae_m, mae_lo, mae_hi = boot_ci(ae, np.mean, 3000, 701)
        br_m, br_lo, br_hi = boot_ci(bs, np.mean, 3000, 702)
        auc_m, auc_lo, auc_hi = boot_ci(np.arange(len(yt)), lambda ix: roc_auc_score(yt[ix], vs[ix]), 1500, 703)
        diag_rows.append({
            "cohort": "audit_3seed_13824",
            "predictor": label_map[kind],
            "params": param_map[kind],
            "n_obs": len(df_k),
            "latency_mae_s": round(mae_m, 4),
            "mae_ci95_low": round(mae_lo, 4),
            "mae_ci95_high": round(mae_hi, 4),
            "quality_brier": round(br_m, 4),
            "brier_ci95_low": round(br_lo, 4),
            "brier_ci95_high": round(br_hi, 4),
            "violation_roc_auc": round(auc_m, 4),
            "auc_ci95_low": round(auc_lo, 4),
            "auc_ci95_high": round(auc_hi, 4),
        })
    # Also add Analytic audit baseline from metrics.json
    m0 = json.loads((AUDIT_DIR / "rssm_seed2026_frozen" / "metrics.json").read_text())
    diag_rows.append({
        "cohort": "audit_3seed_13824",
        "predictor": "Analytic baseline",
        "params": 0,
        "n_obs": 4608,
        "latency_mae_s": round(float(m0["baseline"]["analytic_latency_mae_ms"]) / 1000.0, 4),
        "mae_ci95_low": np.nan,
        "mae_ci95_high": np.nan,
        "quality_brier": round(float(m0["baseline"]["training_prevalence_quality_brier"]), 4),
        "brier_ci95_low": np.nan,
        "brier_ci95_high": np.nan,
        "violation_roc_auc": np.nan,
        "auc_ci95_low": np.nan,
        "auc_ci95_high": np.nan,
    })

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(OUTDIR / "DynaOrch_4_5_PredictorDiagnostics.csv", index=False, quoting=csv.QUOTE_ALL)
    print("[DIAG] Predictor diagnostics:\n", df_diag.to_string(index=False), flush=True)
    return df_diag


def run_overhead_sensitivity(check, pred_bundle, normalizer, calib, actor, regs_fit, fit_dp_prior, fit_sem_mean, base_cfg, ref_chk, node_of, reg_of):
    specs = [
        ("Reference (3, 4, 32)",   "Ref",  dict(proposer_mode="grpo", K=3, H=4, N=32)),
        ("Vary K: K=1 (1, 4, 32)", "K",    dict(proposer_mode="grpo", K=1, H=4, N=32)),
        ("Vary K: K=2 (2, 4, 32)", "K",    dict(proposer_mode="grpo", K=2, H=4, N=32)),
        ("AllCandidates (all, 4, 32)", "K", dict(proposer_mode="all", K=4, H=4, N=32)),
        ("Vary H: H=1 (3, 1, 32)", "H",    dict(proposer_mode="grpo", K=3, H=1, N=32)),
        ("Vary H: H=2 (3, 2, 32)", "H",    dict(proposer_mode="grpo", K=3, H=2, N=32)),
        ("Vary H: H=6 (3, 6, 32)", "H",    dict(proposer_mode="grpo", K=3, H=6, N=32)),
        ("Vary N: N=8 (3, 4, 8)",  "N",    dict(proposer_mode="grpo", K=3, H=4, N=8)),
        ("Vary N: N=16 (3, 4, 16)","N",    dict(proposer_mode="grpo", K=3, H=4, N=16)),
        ("Vary N: N=64 (3, 4, 64)","N",    dict(proposer_mode="grpo", K=3, H=4, N=64)),
    ]
    rows = []
    for label, sweep_dim, sp in specs:
        cfg_s = dict(base_cfg, N=sp["N"])
        df_v, rec = run_variant(
            label, None, check, pred_bundle, normalizer, calib, actor,
            regs_fit, fit_dp_prior, fit_sem_mean, cfg_s, ref_chk, node_of, reg_of,
            H=sp["H"], proposer_mode=sp["proposer_mode"], K=sp["K"], enable_probe=True,
        )
        # Compute realized Kt cleanly: min(K, legal_len) for each step using MultiNodeSession mask
        kt_vals = []
        for ep_id, ep in enumerate(check["episodes"]["train"]):
            sess = MultiNodeSession(ep, check["catalog"], check["nodes"], check["config"])
            while not sess.env.done:
                t = sess.env.cursor
                sess.begin_decision(enable_probe=True)
                legal_n = sum(1 for a in range(4) if sess.mask()[a])
                kt_vals.append(legal_n if sp["proposer_mode"] == "all" else min(sp["K"], legal_n))
                act = int(df_v[(df_v.episode == ep_id) & (df_v.step == t)]["joint_action"].iloc[0])
                sess.step(act)
            sess.env.drain()

        dms = df_v["decision_ms"].to_numpy(dtype=np.float64)
        ot_arr = 100.0 * df_v["joint_satisfied"].to_numpy(dtype=np.float64)
        lat_arr = df_v["latency_s"].to_numpy(dtype=np.float64)
        dms_m, dms_lo, dms_hi = boot_ci(dms, np.mean, 3000, 801)
        ot_m, ot_lo, ot_hi = boot_ci(ot_arr, np.mean, 4000, 802)
        p95_m, p95_lo, p95_hi = boot_ci(lat_arr, boot_p95, 2000, 803)

        rows.append({
            "setting": label,
            "sweep_dim": sweep_dim,
            "K": sp["K"] if sp["proposer_mode"] != "all" else "all",
            "H": sp["H"],
            "N": sp["N"],
            "mean_kt": round(float(np.mean(kt_vals)), 2),
            "mean_decision_ms": round(dms_m, 2),
            "decision_ms_ci95_low": round(dms_lo, 2),
            "decision_ms_ci95_high": round(dms_hi, 2),
            "p95_decision_ms": round(float(np.percentile(dms, 95)), 2),
            "on_time_correct_pct": round(ot_m, 2),
            "ot_ci95_low": round(ot_lo, 2),
            "ot_ci95_high": round(ot_hi, 2),
            "p95_s": round(float(rec["p95_s"]), 2),
            "p95_ci95_low": round(p95_lo, 2),
            "p95_ci95_high": round(p95_hi, 2),
        })
        print(f"[OVERHEAD] {label:28s} | Kt={np.mean(kt_vals):.2f} | mean={dms_m:.2f}ms [{dms_lo:.2f},{dms_hi:.2f}] | p95={np.percentile(dms,95):.2f}ms | OT={ot_m:.2f}% | P95_e2e={rec['p95_s']:.2f}s", flush=True)

    df_ov = pd.DataFrame(rows)
    # Verify exact consistency with Table 2
    ref_row = df_ov[df_ov.setting == "Reference (3, 4, 32)"].iloc[0]
    all_row = df_ov[df_ov.setting == "AllCandidates (all, 4, 32)"].iloc[0]
    h1_row = df_ov[df_ov.setting == "Vary H: H=1 (3, 1, 32)"].iloc[0]
    assert abs(ref_row["on_time_correct_pct"] - 74.33) < 0.02 and abs(ref_row["p95_s"] - 20.75) < 0.02, ref_row
    assert abs(all_row["on_time_correct_pct"] - 73.85) < 0.02 and abs(all_row["p95_s"] - 20.84) < 0.02, all_row
    assert abs(h1_row["on_time_correct_pct"] - 73.61) < 0.02 and abs(h1_row["p95_s"] - 20.66) < 0.02, h1_row

    df_ov.to_csv(OUTDIR / "DynaOrch_4_5_Table7_Overhead.csv", index=False, quoting=csv.QUOTE_ALL)
    return df_ov


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    bundle, fit, check, _, _ = load(".", "artifacts/multinode/full_dispatch_inputs_20261028.pt", "cpu")
    export_section42_load_ci(check)
    export_section43_ablation_ci()

    meta = json.loads((SEC_V2 / "text_s32_metadata.json").read_text())
    base_cfg = meta["selected_config"]
    model_dir = Path("artifacts/multinode")
    init_dir = model_dir / "dispatch_grpo_init_20261028"
    ckpt = Path("runs/routing/dispatch_multiseed_cuda_20261028_135628_1582/jobs/exact_seed2026/attempt_001/best.pt")
    args = argparse.Namespace(
        root=".",
        inputs=str(model_dir / "full_dispatch_inputs_20261028.pt"),
        components=str(init_dir / "fit_components.pt"),
        warmstart=str(init_dir / "warmstart.pt"),
        checkpoint=str(ckpt),
        device="cpu",
    )
    ctx = frozen_context(args)
    pred_bundle = ctx["restored"]["predictor"]
    normalizer = ctx["restored"]["normalizer"]
    indices = sorted({i for n in fit["nodes"] for i in n["instances"]})
    node_of = [a["node_index"] for a in fit["actions"][:4]]
    reg_of = [a["registry_index"] for a in fit["actions"][:4]]
    calib = compute_fit_calibration(fit, pred_bundle, indices, node_of, reg_of)
    actor = _fit_grpo_direct(fit, pred_bundle, normalizer, calib, node_of, reg_of, base_cfg)
    regs_fit = fit_quality(fit, indices)
    ref_chk = pd.read_parquet(SEC_OLD / "analytic_quality_queue.parquet")
    fit_dp_prior = torch.cat([ep["context"][:, 12:17] for ep in fit["episodes"]["train"]]).mean(0)
    fit_sem_rows = [pred_bundle.semantic_index[k] for k in map(tuple, bundle["fit_keys"]) if k in pred_bundle.semantic_index]
    fit_sem_mean = pred_bundle.semantic_bank["embeddings"][fit_sem_rows].mean(0, keepdim=True)

    # Warm-up pass
    warm_data = dict(check, episodes=dict(train=check["episodes"]["train"][:2]))
    _ = run_variant(
        "Warmup", None, warm_data, pred_bundle, normalizer, calib, actor,
        regs_fit, fit_dp_prior, fit_sem_mean, base_cfg,
        ref_chk[ref_chk["episode"] < 2].reset_index(drop=True), node_of, reg_of,
    )

    df_link = run_link_experiment(check, pred_bundle, normalizer, calib, actor, regs_fit, base_cfg, node_of, reg_of, indices)
    df_diag = run_predictor_diagnostics(check, pred_bundle, normalizer, actor, calib, regs_fit, node_of, reg_of)
    df_ov = run_overhead_sensitivity(check, pred_bundle, normalizer, calib, actor, regs_fit, fit_dp_prior, fit_sem_mean, base_cfg, ref_chk, node_of, reg_of)

    print(f"Completed all Section 4.5 CPU experiments & CI exports in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
