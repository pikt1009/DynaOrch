"""CPU-only fixed-budget FIT opportunity audit. No holdout scoring interface."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import pandas as pd
import torch

from .alignment import file_hash, reference_rollout, training_view
from .probe_risk import NumericRisk
from .probe_risk_grpo import (RiskController, actor_for, attach_feedback, fit_policy,
    restore_actor, _reference_state)
from .probe_risk_opportunity import (access_summary, difference, dispatch_branches,
    observed_rollout, opportunity_summary, outcome, select_positions, signature)
from .probe_risk_runtime import PostProbeRisk, risk_rollout
from .probe_risk_train import load_inputs
from .probe_risk_transfer import collect_branches
from .probe_risk_warmstart import prepare_warmstart_batch, fit_counterfactual_warmstart
from .service_quality import QualityConstraint
from .session import digest
from ..world_model.features import RunningNormalizer


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def reconstruct_raw(fit, restored, scorer, cutoffs, plan, source, out, baseline):
    reports = {}
    keys = sorted(map(tuple, plan["fit_keys"]))
    config = torch.load(source / "aggregation/warmstart.pt", weights_only=True, map_location="cpu")["config"]
    for arm in ("static", "aggregation"):
        old = json.loads((source / arm / "training_report.json").read_text(encoding="utf-8"))
        if old["warmstart"]["selected"]["stage"] != 0 or old["warmstart"]["progress_gate"]:
            raise ValueError("Raw reconstruction requires recorded epoch-zero fallback; do not guess a missing intermediate actor")
        corpora = [torch.load(source / arm / ("corpus_" + str(number) + ".pt"), weights_only=True,
            map_location="cpu") for number in range(plan["warmstart"]["rounds"])]
        final = corpora[-1]
        combined = dict(final, states=torch.cat([item["states"] for item in corpora]),
            returns=torch.cat([item["returns"] for item in corpora]))
        actor = actor_for(fit, config, "cpu")
        batch = prepare_warmstart_batch(combined, training_keys=keys,
            initializer_binding=final["initializer_binding"], predictor_sha256=restored["predictor"].checkpoint_hash,
            state_dim=actor.policy_net[0].in_features)
        budget = plan["warmstart"]
        snapshots = fit_counterfactual_warmstart(actor, batch, dict(seed=plan["seed"],
            epochs=budget["gradient_steps_per_round"], learning_rate=budget["learning_rate"],
            batch_size=len(batch["actions"]), checkpoint_every=budget["gradient_steps_per_round"] // 2))
        raw = snapshots[-1]
        recorded = old["warmstart"]["history"][-1]
        if abs(raw["loss"] - recorded["loss"]) > 1e-6:
            raise ValueError("Warmstart raw reconstruction failed original TRAIN loss check")
        rows = risk_rollout(fit, fit["episodes"]["train"], restored["predictor"], scorer, cutoffs,
            controller=RiskController(actor, restored["normalizer"], sampling=False, seed=plan["seed"], epsilon=0.))
        torch.save(raw, out / (arm + "_raw_warmstart.pt"))
        pd.DataFrame(rows).to_parquet(out / (arm + "_raw_warmstart_fit.parquet"), index=False)
        reports[arm] = dict(raw_loss=raw["loss"], original_loss=recorded["loss"],
            raw_warmstart=outcome(rows), raw_vs_initializer=difference(rows, baseline),
            changed_dispatch=sum(a["joint_action"] != b["joint_action"] for a, b in zip(rows, baseline)),
            changed_service_records=sum(signature(a) != signature(b) for a, b in zip(rows, baseline)),
            original_fit_selection=old["warmstart"]["selected"],
            original_grpo_selected_epoch=old["grpo_best_epoch"])

    # Both original TRAIN experiments reached identical epoch-zero actors and identical GRPO histories.
    histories = [json.loads((source / arm / "grpo/history.json").read_text(encoding="utf-8"))
        for arm in ("static", "aggregation")]
    for left, right in zip(*histories):
        if any(left["train"][key] != right["train"][key] for key in
                ("joint", "quality", "mean_latency_s", "probes", "mean_reward")):
            raise ValueError("Original GRPO paths differ; cannot alias raw reconstruction")
    captured = []
    def observe(payload):
        epoch = payload["epoch"]
        original = histories[0][epoch]["train"]
        values = outcome(payload["rows"])
        count = len(payload["rows"])
        if (abs(values["joint"] / count - original["joint"]) > 1e-12 or
                abs(values["quality"]["gsm8k"] + values["quality"]["mbpp"] - original["quality"] * count) > 1e-8 or
                sum(row["used_probe"] for row in payload["rows"]) != original["probes"] or
                abs(values["reward"] / count - original["mean_reward"]) > 1e-10):
            raise ValueError("Raw GRPO reconstruction differs from original TRAIN history")
        torch.save({key: payload[key] for key in ("epoch", "router")}, out / ("raw_grpo_epoch_" + str(epoch) + ".pt"))
        pd.DataFrame(payload["rows"]).to_parquet(out / ("raw_grpo_epoch_" + str(epoch) + "_fit.parquet"), index=False)
        captured.append(dict(epoch=epoch, outcome=values, vs_initializer=difference(payload["rows"], baseline),
            changed_service_records=sum(signature(a) != signature(b) for a, b in zip(payload["rows"], baseline))))
    _, saved, _ = fit_policy(fit, restored, scorer, cutoffs, config, out / "grpo_reconstruction", "cpu",
        epoch_observer=observe)
    reports["raw_grpo"] = dict(epochs=captured, selected_epoch=saved["best_epoch"],
        alias="Original static and aggregation GRPO initialized identically and deterministic TRAIN histories match")
    return reports


def run(args):
    started = time.perf_counter()
    root, source, out = Path(args.root).resolve(), Path(args.source_run).resolve(), Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    plan_path = source.parent / "locked_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if args.positions != 96:
        raise ValueError("Audit position budget locked at 96; changing it requires a separately declared protocol")
    source_files = [path for path in Path(__file__).parent.glob("probe_risk*.py")]
    protocol = dict(protocol="fit_dispatch_opportunity_audit_v1", device="cpu", seed=plan["seed"],
        dispatch_position_budget=96, binary_events="all reachable under initializer",
        selection="task/legal-node-count/probe-status strata, no answer labels or branch rewards",
        source_run=str(source), plan_sha256=file_hash(plan_path),
        source_sha256={path.name: file_hash(path) for path in source_files},
        holdout_scored=False, external_scored=False, reserved_scored=False, candidate_promoted=False)
    dump(out / "protocol.json", protocol)
    artifact, data, restored, bank = load_inputs(root, root / "artifacts/multinode/paired_risk_initializer_20261027.pt", "cpu")
    if file_hash(root / "artifacts/multinode/paired_risk_initializer_20261027.pt") != plan["initializer_sha256"]:
        raise ValueError("Locked initializer changed")
    allowed_fit = set(map(tuple, plan["fit_keys"]))
    excluded = set(map(tuple, artifact["keys"])) - allowed_fit
    if allowed_fit & set(map(tuple, artifact["reserved_keys"])):
        raise ValueError("Audit includes reserved identities")
    fit = training_view(data, allowed_fit, excluded)
    components = torch.load(source / "fit_components.pt", weights_only=True, map_location="cpu")
    if set(map(tuple, components["training_keys"])) != allowed_fit:
        raise ValueError("Fit components belong to a different partition")
    fit["quality_baseline"] = copy.deepcopy(components["quality_baseline"])
    normalizer = RunningNormalizer(len(data["state_names"]))
    for key in ("mean", "std"):
        setattr(normalizer, key, components["normalizer"][key].clone())
    restored["normalizer"] = normalizer
    scorer = PostProbeRisk(bank, NumericRisk.from_state(components["head_state"]), plan["head_variant"])
    cuts = components["cutoffs"]
    saved = torch.load(source / "aggregation/grpo/best.pt", weights_only=True, map_location="cpu")
    actor = restore_actor(saved, fit, restored, scorer, cuts, "cpu")
    baseline, events = observed_rollout(fit, restored["predictor"], scorer, cuts, actor, normalizer)
    plain = risk_rollout(fit, fit["episodes"]["train"], restored["predictor"], scorer, cuts,
        controller=RiskController(actor, normalizer, sampling=False, seed=plan["seed"], epsilon=0.))
    if [signature(row) for row in baseline] != [signature(row) for row in plain]:
        raise ValueError("Observation changed original rollout behavior")
    dump(out / "dispatch_events.json", events)
    pd.DataFrame(baseline).to_parquet(out / "initializer_fit.parquet", index=False)
    print("FIT causal coverage " + json.dumps(access_summary(events)), flush=True)
    reconstruction_started = time.perf_counter()
    raw = reconstruct_raw(fit, restored, scorer, cuts, plan, source, out, baseline)
    dump(out / "raw_candidates.json", raw)
    reconstruction_s = time.perf_counter() - reconstruction_started
    print("Raw candidates reconstructed; holdout remains unscored", flush=True)
    reference = reference_rollout(fit, fit["episodes"]["train"])
    refs = {index: [row for row in reference if row["episode"] == index]
        for index in range(len(fit["episodes"]["train"]))}
    constraint = QualityConstraint(_reference_state(reference), training_reference="same_stream")
    binary_started = time.perf_counter()
    corpus = collect_branches(actor, fit, restored["predictor"], scorer, cuts, normalizer, refs, constraint,
        budget=100000, seed=plan["seed"])
    torch.save(corpus, out / "all_binary_branches.pt")
    binary_good = []
    binary_reward_good = []
    for record in corpus["records"]:
        skip, keep = record["branches"]
        if skip["joint"] > keep["joint"] and all(skip["quality"][task] >= keep["quality"][task] for task in keep["quality"]):
            binary_good.append({key: record[key] for key in ("episode", "step", "phase")})
        if skip["raw_return_to_go"] > keep["raw_return_to_go"] + 1e-8:
            binary_reward_good.append({key: record[key] for key in ("episode", "step", "phase")})
    binary_s = time.perf_counter() - binary_started
    print("All binary events audited: " + str(len(corpus["events"])), flush=True)
    chosen = select_positions(events, budget=96, seed=plan["seed"])
    dump(out / "selected_dispatch_positions.json", chosen)
    branch_started = time.perf_counter()
    branches = dispatch_branches(fit, restored["predictor"], scorer, cuts, actor, normalizer, events=chosen,
        progress=lambda done, total, count: print(f"Dispatch audit {done}/{total}; branches={count}", flush=True))
    dump(out / "dispatch_branches.json", branches)
    branch_s = time.perf_counter() - branch_started
    result = dict(protocol=protocol, fit_requests=len(allowed_fit), fit_occurrences=len(baseline),
        initializer=outcome(baseline), raw_candidates=raw, access=access_summary(events),
        binary=dict(events=len(corpus["events"]), reward_improving_skips=len(binary_reward_good),
            quality_preserving_joint_improving_skips=len(binary_good), events_good=binary_good),
        dispatch=opportunity_summary(branches),
        elapsed_s=time.perf_counter() - started, raw_reconstruction_s=reconstruction_s,
        binary_audit_s=binary_s, dispatch_audit_s=branch_s,
        functionality_verified=True, cpu_effect_gate=False, paper_qualified=False,
        recommended_gpu_run=False, holdout_scored=False, external_scored=False, reserved_scored=False,
        limitations=["hindsight single dispatch intervention, not a deployable policy or global oracle",
            "only 96 dispatch positions sampled label-blind; opportunity counts are not an exhaustive upper bound",
            "binary audit only covers events reachable through current trigger and score rules",
            "frozen upstream model historically exposed; no blind generalization claim",
            "fixed residency, no migration or real reload claim; measured controller compute excluded from service clock"])
    dump(out / "summary.json", result)
    dump(out / "evidence_manifest.json", dict(source_run_files={str(path.relative_to(source)): file_hash(path)
        for path in source.rglob("*") if path.is_file() and path.suffix in (".pt", ".json") and "holdout" not in path.name
        and path.name not in ("summary.json", "per_task_paired_uncertainty.json")},
        outputs={str(path.relative_to(out)): file_hash(path) for path in out.rglob("*") if path.is_file()}))
    print(json.dumps({key: result[key] for key in ("dispatch", "binary", "elapsed_s")}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--positions", type=int, default=96)
    args = parser.parse_args()
    existed = Path(args.out_dir).exists()
    try:
        run(args)
    except Exception as error:
        out = Path(args.out_dir)
        if not existed and out.is_dir() and not (out / "failure.json").exists():
            dump(out / "failure.json", dict(error=repr(error), holdout_scored=False, reserved_scored=False))
        raise


if __name__ == "__main__":
    main()
