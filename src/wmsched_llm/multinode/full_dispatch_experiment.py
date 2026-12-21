"""Bound full-dispatch training and frozen internal-check controls on CPU/CUDA."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import pandas as pd
import torch
import yaml

from .alignment import _plain, file_hash, reference_rollout, training_view
from .alignment_report import paired_interval
from .full_dispatch_bundle import validate as validate_bundle, unpack_bank
from .full_dispatch import dispatch_actor, rollout
from .full_dispatch_train import train, restore
from .predictor import FrozenNodePredictor
from .probe_risk import NumericRisk
from .probe_risk_grpo import actor_for
from .probe_risk_runtime import PostProbeRisk
from .probe_risk_transfer import fit_components
from .probe_risk_transfer_run import annotate, describe
from .session import digest
from ..world_model.features import RunningNormalizer


def effect_gate(comparisons):
    point = all(item["sum"] >= 0 for item in comparisons["quality"].values())
    robust = point and all(item["ci95"][0] >= 0 for item in comparisons["quality"].values())
    return dict(point_quality_pass=point, uncertainty_quality_pass=robust,
        point_joint_gain=comparisons["joint"]["sum"] > 0,
        robust_benefit_pass=robust and comparisons["joint"]["ci95"][0] > 0)


def compare(rows, reference):
    first, second = pd.DataFrame(annotate(copy.deepcopy(rows))), pd.DataFrame(annotate(copy.deepcopy(reference)))
    return dict(quality={task: paired_interval(first.loc[first.task == task], second.loc[second.task == task], "quality")
        for task in sorted(first.task.unique())}, joint=paired_interval(first, second, "joint_satisfied"),
        latency=paired_interval(first, second, "latency_s"))


def load(root, bundle_path, device):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    root = Path(root).resolve()
    bundle = torch.load(bundle_path, weights_only=True, map_location="cpu")
    validate_bundle(bundle)
    for name in ("dataset", "predictor"):
        path = (root / bundle[name + "_path"]).resolve()
        if not path.is_relative_to(root) or file_hash(path) != bundle[name + "_sha256"]:
            raise ValueError("Missing or mismatched bound input: " + name)
    data = torch.load(root / bundle["dataset_path"], weights_only=True, map_location="cpu")
    predictor = FrozenNodePredictor(data, bundle["dataset_sha256"], root / bundle["predictor_path"], device)
    fit = training_view(data, set(map(tuple, bundle["fit_keys"])), set(map(tuple, bundle["check_keys"])))
    check = training_view(data, set(map(tuple, bundle["check_keys"])), set(map(tuple, bundle["fit_keys"])))
    return bundle, fit, check, predictor, unpack_bank(bundle["bank"])


def run(args):
    began = time.perf_counter()
    torch.set_num_threads(4)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for name in ("hidden_dim", "teacher_positions", "warmstart_epochs", "checkpoint_every", "batch_size",
            "grpo_epochs", "groups_per_epoch", "group_size", "update_epochs"):
        if type(config.get(name)) is not int or config[name] < 1:
            raise ValueError("Invalid fixed full-dispatch budget: " + name)
    if config["group_size"] < 2 or not 0 <= config["epsilon"] < 1:
        raise ValueError("Invalid dispatch sampling budget")
    bundle, fit, check, predictor, bank = load(args.root, args.inputs, args.device)
    if config["seed"] != bundle["seed"]:
        raise ValueError("Input partition and training seed differ")
    if args.preflight_only:
        result = dict(preflight_passed=True, device=args.device, fit_requests=len(bundle["fit_keys"]),
            check_requests=len(bundle["check_keys"]), predictor_sha256=predictor.checkpoint_hash,
            no_llm_inference=True, reserved_scored=False)
        print(json.dumps(result, indent=2), flush=True)
        return result
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__).with_name(name) for name in
        ("full_dispatch.py", "full_dispatch_train.py", "full_dispatch_bundle.py", "probe_risk_runtime.py")]
    protocol = dict(inputs_sha256=file_hash(args.inputs), config_sha256=file_hash(args.config),
        bundle_binding=bundle["binding"], source_sha256={path.name: file_hash(path) for path in sources},
        device=args.device, selection="FIT quality then original reward; final internal check once",
        original_holdout_scored=False, external_scored=False, reserved_scored=False)
    if args.evaluate_only:
        protocol.update(checkpoint_sha256=file_hash(args.checkpoint), components_sha256=file_hash(args.components))
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.evaluate_only:
        components = torch.load(args.components, weights_only=True, map_location="cpu")
        if components["bundle_binding"] != bundle["binding"]:
            raise ValueError("Frozen fit components and portable inputs differ")
        normalizer = RunningNormalizer(len(fit["state_names"]))
        for key in ("mean", "std"): setattr(normalizer, key, components["normalizer"][key])
        scorer = PostProbeRisk(bank, NumericRisk.from_state(components["head_state"]), config["head_variant"])
        cutoffs = components["cutoffs"]
        fit["quality_baseline"] = components["quality_baseline"]
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if saved["config"] != config: raise ValueError("Frozen training config mismatch")
    else:
        fitted = fit_components(fit, predictor, bank, variant=config["head_variant"], candidate=config["candidate"])
        normalizer, scorer, cutoffs = fitted["normalizer"], fitted["scorer"], fitted["cutoffs"]
        components = dict(bundle_binding=bundle["binding"], head_state=scorer.head.state(), cutoffs=cutoffs,
            normalizer=normalizer.state_dict(), quality_baseline=fit["quality_baseline"], fit_keys=bundle["fit_keys"])
        torch.save(components, output / "fit_components.pt")
    check["quality_baseline"] = copy.deepcopy(fit["quality_baseline"])
    restored = dict(normalizer=normalizer, predictor=predictor)
    binary = actor_for(fit, dict(seed=config["seed"], hidden_dim=64), args.device)
    if args.evaluate_only:
        trained = dict(checkpoint=saved, warmstart=None, report=dict(weights_updated=False))
    else:
        trained = train(fit, restored, scorer, cutoffs, binary, config, output / "policy", args.device)
    if args.fit_only or (not args.evaluate_only and trained["checkpoint"]["stage"] == "initializer"):
        verified_fit = None
        if args.evaluate_only:
            loaded = restore(saved, fit, restored, scorer, cutoffs, binary, args.device)
            rows, _ = rollout(fit, predictor, scorer, cutoffs, normalizer, loaded, binary, candidate=config["candidate"])
            repeated, _ = rollout(fit, predictor, scorer, cutoffs, normalizer, loaded, binary, candidate=config["candidate"])
            fields = ("joint_action", "quality", "latency_s", "probe_s", "probe_status", "switch_s")
            if len(rows) != len(repeated) or any(any(a[k] != b[k] for k in fields) for a, b in zip(rows, repeated)):
                raise ValueError("Frozen FIT trace does not reproduce")
            original = Path(args.checkpoint).parent / "selected_fit.parquet"
            if original.exists():
                source_rows = pd.read_parquet(original).to_dict("records")
                if len(rows) != len(source_rows) or any(any(a[k] != b[k] for k in fields) for a, b in zip(rows, source_rows)):
                    raise ValueError("Frozen FIT trace differs from training-selected source trace")
            pd.DataFrame(rows).to_parquet(output / "frozen_fit.parquet", index=False)
            verified_fit = dict(metrics=describe(annotate(rows)), source_trace_available=original.exists())
        result = dict(protocol="full_dispatch_fit_gate_v1", training=trained["report"],
            internal_check_scored=False, fit_only=True, technical_ready=True,
            frozen_match=True, candidate_promoted=False, gpu_run_recommended=False,
            original_holdout_scored=False, external_scored=False, reserved_scored=False,
            elapsed_s=time.perf_counter() - began,
            reason="Explicit FIT-only run or no FIT-qualified progress; internal check not consumed")
        result["frozen_fit_verification"] = verified_fit
        (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key != "training"}, indent=2), flush=True)
        return result
    raw_arms = {"binary_initializer": dispatch_actor(fit, config, args.device),
        "full_dispatch": restore(trained["checkpoint"], check, restored, scorer, cutoffs, binary, args.device)}
    if trained["warmstart"] is not None:
        raw_arms["warmstart_only"] = restore(trained["warmstart"], check, restored, scorer, cutoffs, binary, args.device)
    traces = {"quality_first": reference_rollout(check, check["episodes"]["train"])}
    deterministic = ("joint_action", "quality", "latency_s", "probe_s", "probe_status", "switch_s")
    for name, actor in raw_arms.items():
        rows, controller = rollout(check, predictor, scorer, cutoffs, normalizer, actor, binary, candidate=config["candidate"])
        repeated, _ = rollout(check, predictor, scorer, cutoffs, normalizer, actor, binary, candidate=config["candidate"])
        if any(any(a[key] != b[key] for key in deterministic) for a, b in zip(rows, repeated)) or len(rows) != len(repeated):
            raise ValueError("Frozen internal-check actions/costs do not reproduce")
        traces[name] = rows
    metrics = {name: describe(annotate(rows)) for name, rows in traces.items()}
    comparisons = {reference: compare(traces["full_dispatch"], traces[reference])
        for reference in ("quality_first", "binary_initializer")}
    gates = {name: effect_gate(value) for name, value in comparisons.items()}
    effect = gates["quality_first"]["point_quality_pass"] and gates["binary_initializer"]["robust_benefit_pass"]
    for name, rows in traces.items(): pd.DataFrame(rows).to_parquet(output / (name + "_check.parquet"), index=False)
    result = dict(protocol="full_dispatch_internal_check_v1", training=trained["report"],
        metrics=metrics, comparisons=comparisons, gates=gates, cpu_effect_gate=bool(effect),
        technical_ready=True, frozen_match=True, candidate_promoted=False,
        gpu_run_recommended=bool(effect) and args.device == "cpu", paper_qualified=False,
        original_holdout_scored=False, external_scored=False, reserved_scored=False,
        elapsed_s=time.perf_counter() - began,
        limitations=["historically exposed frozen upstream and previous TRAIN diagnostics; not blind test",
            "internal check does not select checkpoints or thresholds", "one seed, conditional queue bootstrap",
            "fixed logical residency; node changes are not model migration", "decision service proxy, not real deployment latency"])
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out-dir")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--components")
    args = parser.parse_args()
    if not args.preflight_only and not args.out_dir: parser.error("--out-dir is required")
    if args.evaluate_only and (not args.checkpoint or not args.components): parser.error("Frozen evaluation requires checkpoint and components")
    run(args)


if __name__ == "__main__":
    main()
