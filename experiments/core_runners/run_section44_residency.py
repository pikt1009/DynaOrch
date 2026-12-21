"""
Section 4.4 Zero-Leakage Experiment Runner:
  - Calibrates q_thresh and eps_mig strictly on `fit` (text fit + vision train), seeds 100..109.
  - Locks parameters and runs once on 20 disjoint held-out drift replicates (seeds 0..19)
    built from `check` text (140 unique) + `test` RSVQA-LR (80 unique).
  - Exports Table 3 (tab:slow), Table 4 (tab:coordination), 95% paired bootstrap CIs,
    and rolling drift trajectories to section44_outputs/.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from section44_sim import (
    SimParams,
    build_pools,
    generate_drift_trace,
    load_hardware_profile,
    simulate_trace,
)


OUTDIR = Path("/root/autodl-tmp/dynaorch_section42_v2/section44_outputs")
RATE_TEXT_PRE = 0.23
RATE_IMG_PRE = 0.12
T_TOTAL = 360.0
T_DRIFT = 150.0
BURST_START = 48.0
BURST_END = 62.0
BURST_MULT = 1.65
LULL_START = 50.0
LULL_END = 58.0
DEADLINE_S = 30.0
VAL_SEEDS = list(range(100, 110))
TEST_SEEDS = list(range(0, 20))


def paired_bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(vals)), float(lo), float(hi)


def agg_runs(runs: list[dict]) -> dict:
    p_mem = [r["peak_mem_gib"] for r in runs if r["peak_mem_gib"] is not None]
    bin_mat = np.array([r["bin_ot"] for r in runs], dtype=np.float64)
    bin_mean = []
    for c in range(bin_mat.shape[1]):
        col = bin_mat[:, c]
        valid = col[~np.isnan(col)]
        bin_mean.append(float(np.mean(valid)) if len(valid) > 0 else None)

    return {
        "replicates": len(runs),
        "post_ot_mean_pct": float(np.mean([r["post_ot_pct"] for r in runs])),
        "post_ot_std_pct": float(np.std([r["post_ot_pct"] for r in runs], ddof=1)),
        "pre_img_ot_mean_pct": float(np.mean([r["pre_img_ot_pct"] for r in runs])),
        "pre_txt_ot_mean_pct": float(np.mean([r["pre_txt_ot_pct"] for r in runs])),
        "switches_mean": float(np.mean([r["switches"] for r in runs])),
        "switches_std": float(np.std([r["switches"] for r in runs], ddof=1)),
        "unavail_mean_s": float(np.mean([r["unavail_s"] for r in runs])),
        "unavail_std_s": float(np.std([r["unavail_s"] for r in runs], ddof=1)),
        "peak_mem_gib": float(np.max(p_mem)) if p_mem else None,
        "final_bias_shared_mean_s": float(np.mean([r["final_bias_shared_s"] for r in runs])),
        "final_lam_mean": float(np.mean([r["final_lam"] for r in runs])),
        "per_rep_post_ot": [float(r["post_ot_pct"]) for r in runs],
        "per_rep_pre_img_ot": [float(r["pre_img_ot_pct"]) for r in runs],
        "per_rep_switches": [int(r["switches"]) for r in runs],
        "per_rep_unavail_s": [float(r["unavail_s"]) for r in runs],
        "rolling_15s_ot_pct": bin_mean,
    }


def main() -> None:
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    hw = load_hardware_profile()
    t_fit, t_chk, v_fit, v_chk = build_pools()

    assert {r["request_id"] for r in t_fit}.isdisjoint({r["request_id"] for r in t_chk})
    assert {r["request_id"] for r in v_fit}.isdisjoint({r["request_id"] for r in v_chk})

    val_traces = {
        s: generate_drift_trace(
            s, t_fit, v_fit, T_TOTAL, T_DRIFT, RATE_TEXT_PRE, RATE_IMG_PRE,
            BURST_START, BURST_END, BURST_MULT, LULL_START, LULL_END, DEADLINE_S
        )
        for s in VAL_SEEDS
    }

    cal_log = {"queue_threshold": [], "eps_mig": [], "no_hysteresis_val": None}
    best_qt = 3
    best_qt_score = -1e18
    for qt in [2, 3, 4]:
        runs = [simulate_trace(val_traces[s], t_fit, hw, "dynaorch", "queue_threshold", SimParams(q_thresh=qt), s, T_TOTAL, T_DRIFT) for s in VAL_SEEDS]
        ag = agg_runs(runs)
        score = ag["post_ot_mean_pct"] + 0.3 * ag["pre_img_ot_mean_pct"] - 0.15 * ag["unavail_mean_s"]
        rec = {"q_thresh": qt, "score": score, **{k: ag[k] for k in ("post_ot_mean_pct", "pre_img_ot_mean_pct", "switches_mean", "unavail_mean_s")}}
        cal_log["queue_threshold"].append(rec)
        print("[CAL qt]", rec)
        if score > best_qt_score:
            best_qt_score = score
            best_qt = qt

    nohys_val_runs = [simulate_trace(val_traces[s], t_fit, hw, "dynaorch", "no_hysteresis", SimParams(eps_mig=0.0, q_thresh=best_qt), s, T_TOTAL, T_DRIFT) for s in VAL_SEEDS]
    nohys_val_ag = agg_runs(nohys_val_runs)
    cal_log["no_hysteresis_val"] = {k: nohys_val_ag[k] for k in ("post_ot_mean_pct", "pre_img_ot_mean_pct", "switches_mean", "unavail_mean_s")}
    print("[CAL no_hysteresis]", cal_log["no_hysteresis_val"])

    best_eps = 4.0
    best_eps_score = -1e18
    for eps in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]:
        runs = [simulate_trace(val_traces[s], t_fit, hw, "dynaorch", "full_cost_aware", SimParams(eps_mig=eps, q_thresh=best_qt), s, T_TOTAL, T_DRIFT) for s in VAL_SEEDS]
        ag = agg_runs(runs)
        score = ag["post_ot_mean_pct"] + 0.3 * ag["pre_img_ot_mean_pct"] - 0.15 * ag["unavail_mean_s"]
        rec = {"eps_mig": eps, "score": score, **{k: ag[k] for k in ("post_ot_mean_pct", "pre_img_ot_mean_pct", "switches_mean", "unavail_mean_s")}}
        cal_log["eps_mig"].append(rec)
        print("[CAL eps]", rec)
        if score > best_eps_score:
            best_eps_score = score
            best_eps = eps

    print(f"LOCKED CALIBRATION: q_thresh={best_qt}, eps_mig={best_eps}")
    locked_params = SimParams(q_thresh=best_qt, eps_mig=best_eps)

    test_traces = {
        s: generate_drift_trace(
            s, t_chk, v_chk, T_TOTAL, T_DRIFT, RATE_TEXT_PRE, RATE_IMG_PRE,
            BURST_START, BURST_END, BURST_MULT, LULL_START, LULL_END, DEADLINE_S
        )
        for s in TEST_SEEDS
    }

    t3_specs = [
        ("Fixed residency", "dynaorch", "fixed"),
        ("Queue-threshold switching", "dynaorch", "queue_threshold"),
        ("Cost-aware without hysteresis", "dynaorch", "no_hysteresis"),
        ("Full cost-aware", "dynaorch", "full_cost_aware"),
    ]
    t3_results, t3_rows = {}, []
    for label, rtr, pol in t3_specs:
        runs = [simulate_trace(test_traces[s], t_fit, hw, rtr, pol, locked_params, s, T_TOTAL, T_DRIFT) for s in TEST_SEEDS]
        ag = agg_runs(runs)
        t3_results[label] = ag
        t3_rows.append({
            "residency_policy": label,
            "post_drift_on_time_correct_pct": round(ag["post_ot_mean_pct"], 2),
            "post_drift_on_time_std_pct": round(ag["post_ot_std_pct"], 2),
            "pre_drift_image_on_time_pct": round(ag["pre_img_ot_mean_pct"], 2),
            "switches": round(ag["switches_mean"], 2),
            "unavailable_s": round(ag["unavail_mean_s"], 2),
            "peak_memory_gib": round(ag["peak_mem_gib"], 2) if ag["peak_mem_gib"] is not None else "N/A",
            "replicates": len(TEST_SEEDS),
        })
        print(f"[TABLE 3] {label:32s}: post={ag['post_ot_mean_pct']:.2f}%, pre_img={ag['pre_img_ot_mean_pct']:.2f}%, sw={ag['switches_mean']:.2f}, unav={ag['unavail_mean_s']:.2f}s, peak={ag['peak_mem_gib']}")

    t4_specs = [
        ("Analytic queue-aware", "Fixed", "analytic", "fixed"),
        ("DynaOrch fast path", "Fixed", "dynaorch", "fixed"),
        ("Analytic queue-aware", "Cost-aware", "analytic", "full_cost_aware"),
        ("DynaOrch fast path", "Cost-aware", "dynaorch", "full_cost_aware"),
    ]
    t4_results, t4_rows = {}, []
    for r_label, s_label, rtr, pol in t4_specs:
        key = f"{r_label} | {s_label}"
        if rtr == "dynaorch" and pol == "fixed":
            ag = t3_results["Fixed residency"]
        elif rtr == "dynaorch" and pol == "full_cost_aware":
            ag = t3_results["Full cost-aware"]
        else:
            runs = [simulate_trace(test_traces[s], t_fit, hw, rtr, pol, locked_params, s, T_TOTAL, T_DRIFT) for s in TEST_SEEDS]
            ag = agg_runs(runs)
        t4_results[key] = ag
        t4_rows.append({
            "fast_router": r_label,
            "residency": s_label,
            "post_drift_on_time_correct_pct": round(ag["post_ot_mean_pct"], 2),
            "post_drift_on_time_std_pct": round(ag["post_ot_std_pct"], 2),
            "pre_drift_image_on_time_pct": round(ag["pre_img_ot_mean_pct"], 2),
            "switches": round(ag["switches_mean"], 2),
            "unavailable_s": round(ag["unavail_mean_s"], 2),
            "peak_memory_gib": round(ag["peak_mem_gib"], 2) if ag["peak_mem_gib"] is not None else "N/A",
            "replicates": len(TEST_SEEDS),
        })
        print(f"[TABLE 4] {key:36s}: post={ag['post_ot_mean_pct']:.2f}%, pre_img={ag['pre_img_ot_mean_pct']:.2f}%, sw={ag['switches_mean']:.2f}, unav={ag['unavail_mean_s']:.2f}s")

    af = np.array(t4_results["Analytic queue-aware | Fixed"]["per_rep_post_ot"])
    df_ = np.array(t4_results["DynaOrch fast path | Fixed"]["per_rep_post_ot"])
    ac = np.array(t4_results["Analytic queue-aware | Cost-aware"]["per_rep_post_ot"])
    dc = np.array(t4_results["DynaOrch fast path | Cost-aware"]["per_rep_post_ot"])

    delta_ana = ac - af
    delta_dyna = dc - df_
    interaction = delta_dyna - delta_ana

    nohys_sw = np.array(t3_results["Cost-aware without hysteresis"]["per_rep_switches"], dtype=float)
    full_sw = np.array(t3_results["Full cost-aware"]["per_rep_switches"], dtype=float)
    nohys_unav = np.array(t3_results["Cost-aware without hysteresis"]["per_rep_unavail_s"], dtype=float)
    full_unav = np.array(t3_results["Full cost-aware"]["per_rep_unavail_s"], dtype=float)

    ci_stats = {
        "delta_analytic_pp": paired_bootstrap_ci(delta_ana),
        "delta_dyna_pp": paired_bootstrap_ci(delta_dyna),
        "interaction_pp": paired_bootstrap_ci(interaction),
        "dyna_vs_ana_cost_aware_pp": paired_bootstrap_ci(dc - ac),
        "full_vs_nohys_switches_diff": paired_bootstrap_ci(full_sw - nohys_sw),
        "full_vs_nohys_unavail_diff_s": paired_bootstrap_ci(full_unav - nohys_unav),
    }
    print("\n=== PAIRED BOOTSTRAP 95% CIs (20 replicates, 10,000 resamples) ===")
    for k, (m, lo, hi) in ci_stats.items():
        print(f"  {k:32s}: mean={m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    pd.DataFrame(t3_rows).to_csv(OUTDIR / "DynaOrch_4_4_Table3_Slow.csv", index=False)
    pd.DataFrame(t4_rows).to_csv(OUTDIR / "DynaOrch_4_4_Table4_Coordination.csv", index=False)

    summary_payload = {
        "protocol": {
            "t_total_s": T_TOTAL,
            "t_drift_s": T_DRIFT,
            "rate_text_pre": RATE_TEXT_PRE,
            "rate_text_post": 2.0 * RATE_TEXT_PRE,
            "rate_img_pre": RATE_IMG_PRE,
            "deadline_s": DEADLINE_S,
            "n_fit_text": len(t_fit),
            "n_check_text": len(t_chk),
            "n_train_vision": len(v_fit),
            "n_test_vision": len(v_chk),
            "n_replicates": len(TEST_SEEDS),
            "censored_fraction": 0.0,
        },
        "hardware_profile": asdict(hw),
        "calibration_fit": cal_log,
        "locked_params": asdict(locked_params),
        "table3": t3_results,
        "table4": t4_results,
        "bootstrap_95_ci": {
            k: {"mean": v[0], "ci95_low": v[1], "ci95_high": v[2]} for k, v in ci_stats.items()
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUTDIR / "residency_summary.json").write_text(json.dumps(summary_payload, indent=2))
    print(f"Saved outputs to {OUTDIR} in {summary_payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
