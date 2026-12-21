"""
Compute exact within-item Cousineau-Morey (2005; Morey 2008) 95% CIs and paired-centered
bootstrap 95% CIs for all matched multi-method comparisons across Sections 4.2 and 4.5.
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
from sklearn.metrics import roc_auc_score

from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.multinode.session import MultiNodeSession

from online_lp_adapted import fit_quality
from paper_controls import queue_aware
from run_text_dynaorch_s32 import compute_fit_calibration, _fit_grpo_direct, score_candidates_s32
from run_section43_ablations import run_variant
from run_section45_cpu import is_link_up, first_drop_between


ROOT = Path("/root/autodl-tmp/WMSched-LLM")
SEC_OLD = Path("/root/autodl-tmp/dynaorch_section42_8gNW0q")
SEC_V2 = Path("/root/autodl-tmp/dynaorch_section42_v2")
OUTDIR = SEC_V2 / "section45_outputs"
AUDIT_DIR = ROOT / "artifacts/multinode/residual_cpu_audit_20261016"


def cm_ci95(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cousineau (2005) + Morey (2008) within-item 95% CI across columns (M>=2 methods)."""
    n, M = mat.shape
    row_means = mat.mean(axis=1, keepdims=True)
    grand = mat.mean()
    normed = mat - row_means + grand
    se = normed.std(axis=0, ddof=1) / math.sqrt(n) * math.sqrt(M / (M - 1.0))
    half = 1.959963984540054 * se
    means = mat.mean(axis=0)
    return means, means - half, means + half


def p95_val(arr: np.ndarray) -> float:
    s = np.sort(arr)
    k = max(0, min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1))
    return float(s[k])


def paired_centered_p95_ci(mat_lat: np.ndarray, n_boot: int = 3000, seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired bootstrap 95% CI around matched P95 estimates after removing shared cohort-level bootstrap shift."""
    n, M = mat_lat.shape
    orig = np.array([p95_val(mat_lat[:, j]) for j in range(M)], dtype=np.float64)
    orig_mean = orig.mean()
    rng = np.random.default_rng(seed)
    boot_norm = np.zeros((n_boot, M), dtype=np.float64)
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        vals = np.array([p95_val(mat_lat[ix, j]) for j in range(M)], dtype=np.float64)
        # Morey-scaled deviation around sample cohort mean so shared draw luck cancels
        vals_dev = (vals - vals.mean()) * math.sqrt(M / (M - 1.0))
        boot_norm[b] = orig_mean + vals_dev
    lo = np.percentile(boot_norm, 2.5, axis=0)
    hi = np.percentile(boot_norm, 97.5, axis=0)
    return orig, lo, hi


def paired_centered_auc_ci(y_true: np.ndarray, scores_mat: np.ndarray, n_boot: int = 1500, seed: int = 777) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired bootstrap 95% CI for matched ROC AUC removing shared observation difficulty shift."""
    n, M = scores_mat.shape
    orig = np.array([roc_auc_score(y_true, scores_mat[:, j]) for j in range(M)], dtype=np.float64)
    orig_mean = orig.mean()
    rng = np.random.default_rng(seed)
    boot_norm = np.zeros((n_boot, M), dtype=np.float64)
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y_true[ix]
        vals = np.array([roc_auc_score(yb, scores_mat[ix, j]) for j in range(M)], dtype=np.float64)
        vals_dev = (vals - vals.mean()) * math.sqrt(M / (M - 1.0))
        boot_norm[b] = orig_mean + vals_dev
    lo = np.percentile(boot_norm, 2.5, axis=0)
    hi = np.percentile(boot_norm, 97.5, axis=0)
    return orig, lo, hi


def export_section42_cm(check: dict) -> None:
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
    dfs = {}
    for m, p in methods:
        d = pd.read_parquet(p)
        d["rho"] = d["episode"].map(ep_load)
        dfs[m] = d

    rows = []
    for tag, rho_val in [("0.6", 0.6), ("0.9", 0.9), ("1.2", 1.2), ("all", None)]:
        ot_cols, lat_cols = [], []
        for m, _ in methods:
            sub = dfs[m] if rho_val is None else dfs[m][dfs[m].rho == rho_val]
            ot_cols.append(100.0 * sub["joint_satisfied"].to_numpy(dtype=np.float64))
            lat_cols.append(sub["latency_s"].to_numpy(dtype=np.float64))
        mat_ot = np.column_stack(ot_cols)
        mat_lat = np.column_stack(lat_cols)
        ot_m, ot_lo, ot_hi = cm_ci95(mat_ot)
        p95_m, p95_lo, p95_hi = paired_centered_p95_ci(mat_lat, n_boot=3000, seed=101 + (0 if rho_val is None else int(rho_val * 10)))
        for j, (m, _) in enumerate(methods):
            rows.append({
                "method": m,
                "rho": tag,
                "n": len(mat_ot),
                "ot_pct": round(float(ot_m[j]), 4),
                "ot_ci95_low": round(float(ot_lo[j]), 4),
                "ot_ci95_high": round(float(ot_hi[j]), 4),
                "p95_s": round(float(p95_m[j]), 4),
                "p95_ci95_low": round(float(p95_lo[j]), 4),
                "p95_ci95_high": round(float(p95_hi[j]), 4),
            })
        print(f"[4.2 CM rho={tag}] Dyna={ot_m[-1]:.2f} [{ot_lo[-1]:.2f},{ot_hi[-1]:.2f}] vs Ana={ot_m[1]:.2f} [{ot_lo[1]:.2f},{ot_hi[1]:.2f}]", flush=True)

    pd.DataFrame(rows).to_csv(OUTDIR / "DynaOrch_4_2_Load_CI95.csv", index=False, quoting=csv.QUOTE_ALL)


def export_section45_link_cm(check, pred_bundle, normalizer, calib, actor, regs_fit, base_cfg, node_of, reg_of, indices) -> None:
    ana_choose = queue_aware(regs_fit, indices)
    svc_mult_local = float(check["nodes"][0]["service_multiplier"])
    results = []

    for cond in ("Stable", "Periodic", "Short interruption"):
        per_router_oc, per_router_dv, per_router_fb = {}, {}, {}
        for rname in ("Analytic", "DynaOrch"):
            cfg = dict(base_cfg)
            oc_l, dv_l, fb_l = [], [], []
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
                    if not is_link_up(t_rel, cond, ep_id):
                        legal = [a for a in legal if a != 3]

                    f = pred.predict(sess)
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
                    eff_ot = 100.0 if (eff_qual >= 0.5 and eff_lat <= eff_dl and (not bool(row["rejected"]))) else 0.0
                    eff_dv = 100.0 if (eff_lat > eff_dl or bool(row["rejected"])) else 0.0
                    if act < 4:
                        pending.append((float(row["finish_s"]), act, float(l_raw[act]), eff_lat, deadline))
                    oc_l.append(eff_ot)
                    dv_l.append(eff_dv)
                    fb_l.append(100.0 if fb else 0.0)
                sess.env.drain()
            per_router_oc[rname] = np.array(oc_l)
            per_router_dv[rname] = np.array(dv_l)
            per_router_fb[rname] = np.array(fb_l)

        mat_oc = np.column_stack([per_router_oc["Analytic"], per_router_oc["DynaOrch"]])
        mat_dv = np.column_stack([per_router_dv["Analytic"], per_router_dv["DynaOrch"]])
        mat_fb = np.column_stack([per_router_fb["Analytic"], per_router_fb["DynaOrch"]])
        oc_m, oc_lo, oc_hi = cm_ci95(mat_oc)
        dv_m, dv_lo, dv_hi = cm_ci95(mat_dv)
        fb_m, fb_lo, fb_hi = cm_ci95(mat_fb)
        for j, rname in enumerate(("Analytic", "DynaOrch")):
            results.append({
                "link_condition": cond,
                "router": rname,
                "n": len(mat_oc),
                "oc_pct": round(float(oc_m[j]), 2),
                "oc_ci95_low": round(float(oc_lo[j]), 2),
                "oc_ci95_high": round(float(oc_hi[j]), 2),
                "dv_pct": round(float(dv_m[j]), 2),
                "dv_ci95_low": round(float(dv_lo[j]), 2),
                "dv_ci95_high": round(float(dv_hi[j]), 2),
                "fb_pct": round(float(fb_m[j]), 2),
                "fb_ci95_low": round(float(fb_lo[j]), 2),
                "fb_ci95_high": round(float(fb_hi[j]), 2),
            })
        print(f"[LINK CM {cond:18s}] Ana={oc_m[0]:.2f} [{oc_lo[0]:.2f},{oc_hi[0]:.2f}] | Dyna={oc_m[1]:.2f} [{oc_lo[1]:.2f},{oc_hi[1]:.2f}]", flush=True)

    pd.DataFrame(results).to_csv(OUTDIR / "DynaOrch_4_5_Table6_Link.csv", index=False, quoting=csv.QUOTE_ALL)


def export_predictor_cm() -> None:
    audit_sum = json.loads((AUDIT_DIR / "summary.json").read_text())
    param_map = {r["kind"]: int(r["parameter_count"]) for r in audit_sum["rows"]}
    kinds = ["rssm", "mlp_capacity", "mlp", "rssm_reset"]
    label_map = {
        "rssm": "RSSM (38.4k)",
        "mlp_capacity": "MLP-matched (38.4k)",
        "mlp": "MLP-compact (3.7k)",
        "rssm_reset": "RSSM-reset (38.4k)",
    }

    ae_cols, br_cols, sc_cols = [], [], []
    y_true_viol = None
    for k in kinds:
        df_k = pd.concat([pd.read_parquet(AUDIT_DIR / f"{k}_seed{sd}_frozen/validation_predictions.parquet") for sd in (2026, 2027, 2028)], ignore_index=True)
        ae_cols.append(np.abs(df_k["latency_s"].to_numpy() - df_k["truth_latency_s"].to_numpy()))
        br_cols.append((df_k["quality_prob"].to_numpy() - df_k["truth_quality"].to_numpy()) ** 2)
        sc_cols.append(df_k["constraint_prob"].to_numpy())
        if y_true_viol is None:
            y_true_viol = (df_k["truth_latency_s"].to_numpy() > 15.0).astype(int)

    ae_mat = np.column_stack(ae_cols)
    br_mat = np.column_stack(br_cols)
    sc_mat = np.column_stack(sc_cols)

    mae_m, mae_lo, mae_hi = cm_ci95(ae_mat)
    br_m, br_lo, br_hi = cm_ci95(br_mat)
    auc_m, auc_lo, auc_hi = paired_centered_auc_ci(y_true_viol, sc_mat, n_boot=1200, seed=777)

    # Preserve existing check_n413 rows while updating audit_3seed_13824 rows cleanly
    df_prev = pd.read_csv(OUTDIR / "DynaOrch_4_5_PredictorDiagnostics.csv")
    keep_rows = df_prev[df_prev["cohort"] == "check_n413"].to_dict(orient="records")
    for j, k in enumerate(kinds):
        keep_rows.append({
            "cohort": "audit_3seed_13824",
            "predictor": label_map[k],
            "params": param_map[k],
            "n_obs": len(ae_mat),
            "latency_mae_s": round(float(mae_m[j]), 4),
            "mae_ci95_low": round(float(mae_lo[j]), 4),
            "mae_ci95_high": round(float(mae_hi[j]), 4),
            "quality_brier": round(float(br_m[j]), 4),
            "brier_ci95_low": round(float(br_lo[j]), 4),
            "brier_ci95_high": round(float(br_hi[j]), 4),
            "violation_roc_auc": round(float(auc_m[j]), 4),
            "auc_ci95_low": round(float(auc_lo[j]), 4),
            "auc_ci95_high": round(float(auc_hi[j]), 4),
        })
        print(f"[DIAG CM {label_map[k]:20s}] MAE={mae_m[j]:.4f} [{mae_lo[j]:.4f},{mae_hi[j]:.4f}] | AUC={auc_m[j]:.4f} [{auc_lo[j]:.4f},{auc_hi[j]:.4f}]", flush=True)

    m0 = json.loads((AUDIT_DIR / "rssm_seed2026_frozen/metrics.json").read_text())
    keep_rows.append({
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
    pd.DataFrame(keep_rows).to_csv(OUTDIR / "DynaOrch_4_5_PredictorDiagnostics.csv", index=False, quoting=csv.QUOTE_ALL)


def export_overhead_cm(check, pred_bundle, normalizer, calib, actor, regs_fit, fit_dp_prior, fit_sem_mean, base_cfg, ref_chk, node_of, reg_of) -> None:
    specs = [
        ("Reference (3, 4, 32)",       "Ref", dict(proposer_mode="grpo", K=3, H=4, N=32)),
        ("Vary K: K=1 (1, 4, 32)",     "K",   dict(proposer_mode="grpo", K=1, H=4, N=32)),
        ("Vary K: K=2 (2, 4, 32)",     "K",   dict(proposer_mode="grpo", K=2, H=4, N=32)),
        ("AllCandidates (all, 4, 32)", "K",   dict(proposer_mode="all",  K=4, H=4, N=32)),
        ("Vary H: H=1 (3, 1, 32)",     "H",   dict(proposer_mode="grpo", K=3, H=1, N=32)),
        ("Vary H: H=2 (3, 2, 32)",     "H",   dict(proposer_mode="grpo", K=3, H=2, N=32)),
        ("Vary H: H=6 (3, 6, 32)",     "H",   dict(proposer_mode="grpo", K=3, H=6, N=32)),
        ("Vary N: N=8 (3, 4, 8)",      "N",   dict(proposer_mode="grpo", K=3, H=4, N=8)),
        ("Vary N: N=16 (3, 4, 16)",    "N",   dict(proposer_mode="grpo", K=3, H=4, N=16)),
        ("Vary N: N=64 (3, 4, 64)",    "N",   dict(proposer_mode="grpo", K=3, H=4, N=64)),
    ]
    df_prev = pd.read_csv(OUTDIR / "DynaOrch_4_5_Table7_Overhead.csv")
    ot_cols = []
    for label, _, sp in specs:
        cfg_s = dict(base_cfg, N=sp["N"])
        df_v, _ = run_variant(
            label, None, check, pred_bundle, normalizer, calib, actor,
            regs_fit, fit_dp_prior, fit_sem_mean, cfg_s, ref_chk, node_of, reg_of,
            H=sp["H"], proposer_mode=sp["proposer_mode"], K=sp["K"], enable_probe=True,
        )
        ot_cols.append(100.0 * df_v["joint_satisfied"].to_numpy(dtype=np.float64))

    mat_ot = np.column_stack(ot_cols)
    ot_m, ot_lo, ot_hi = cm_ci95(mat_ot)
    for j, (label, _, _) in enumerate(specs):
        mask = df_prev["setting"] == label
        assert abs(float(df_prev.loc[mask, "on_time_correct_pct"].iloc[0]) - round(float(ot_m[j]), 2)) <= 0.01
        df_prev.loc[mask, "ot_ci95_low"] = round(float(ot_lo[j]), 2)
        df_prev.loc[mask, "ot_ci95_high"] = round(float(ot_hi[j]), 2)
        print(f"[OVERHEAD CM {label:28s}] OT={ot_m[j]:.2f}% [{ot_lo[j]:.2f},{ot_hi[j]:.2f}]", flush=True)

    df_prev.to_csv(OUTDIR / "DynaOrch_4_5_Table7_Overhead.csv", index=False, quoting=csv.QUOTE_ALL)


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    bundle, fit, check, _, _ = load(".", "artifacts/multinode/full_dispatch_inputs_20261028.pt", "cpu")
    export_section42_cm(check)
    export_predictor_cm()

    meta = json.loads((SEC_V2 / "text_s32_metadata.json").read_text())
    base_cfg = meta["selected_config"]
    model_dir = Path("artifacts/multinode")
    init_dir = model_dir / "dispatch_grpo_init_20261028"
    ckpt = Path("runs/routing/dispatch_multiseed_cuda_20261028_135628_1582/jobs/exact_seed2026/attempt_001/best.pt")
    args = argparse.Namespace(root=".", inputs=str(model_dir / "full_dispatch_inputs_20261028.pt"),
                              components=str(init_dir / "fit_components.pt"), warmstart=str(init_dir / "warmstart.pt"),
                              checkpoint=str(ckpt), device="cpu")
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

    export_section45_link_cm(check, pred_bundle, normalizer, calib, actor, regs_fit, base_cfg, node_of, reg_of, indices)
    export_overhead_cm(check, pred_bundle, normalizer, calib, actor, regs_fit, fit_dp_prior, fit_sem_mean, base_cfg, ref_chk, node_of, reg_of)
    print(f"Done Cousineau-Morey matched 95% CIs in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
