"""Resume only dispatch GRPO from bound FIT components and identical warmstart."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
import yaml
import pandas as pd

from .alignment import file_hash, _plain
from .session import digest
from .dispatch_context import frozen_context
from .dispatch_exact_grpo import finetune
from .full_dispatch_train import restore
from .full_dispatch import rollout
from .probe_risk_opportunity import outcome, signature


def effective_config(config, training_seed=None):
    result = copy.deepcopy(config)
    value = result.get("training_seed", result["seed"]) if training_seed is None else training_seed
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("Invalid optimization training seed")
    if training_seed is not None:
        result["training_seed"] = training_seed
    return result


def run(args):
    torch.set_num_threads(4)
    began = time.perf_counter()
    config = effective_config(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        getattr(args, "training_seed", None))
    for key in ("grpo_epochs", "groups_per_epoch", "group_size", "update_epochs"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError("Positive GRPO budget required: " + key)
    if config["group_size"] < 2 or not 0 <= config["epsilon"] < 1 or not 0 < config["grpo_learning_rate"] < 1:
        raise ValueError("Invalid dispatch GRPO optimization configuration")
    context = frozen_context(args, config)
    bundle, data, restored = context["bundle"], context["fit"], context["restored"]
    scorer, cutoffs, binary = context["scorer"], context["cutoffs"], context["binary"]
    actor, saved = context["actor"], context["saved"]
    norm, predictor = restored["normalizer"], restored["predictor"]
    evidence = dict(inputs_sha256=file_hash(args.inputs), components_sha256=file_hash(args.components),
        binary_checkpoint_sha256=file_hash(Path(args.warmstart).with_name("binary.pt")),
        warmstart_sha256=file_hash(args.warmstart), config_sha256=file_hash(args.config),
        effective_config_sha256=digest(_plain(config)), training_seed=config.get("training_seed", config["seed"]),
        partition_seed=bundle["seed"],
        source_sha256={name: file_hash(Path(__file__).with_name(name)) for name in
            ("dispatch_binary.py", "dispatch_context.py", "dispatch_exact_grpo.py", "dispatch_grpo_experiment.py", "full_dispatch.py", "full_dispatch_train.py")},
        method=args.method, device=args.device, fit_requests=len(bundle["fit_keys"]),
        fit_occurrences=sum(len(ep["request_ids"]) for ep in data["episodes"]["train"]),
        check_scored=False, external_scored=False, reserved_scored=False)
    if args.preflight_only:
        print(json.dumps(dict(evidence, preflight_passed=True), indent=2), flush=True)
        return evidence
    if args.evaluate_only:
        selected = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if selected["config"] != config:
            raise ValueError("Frozen GRPO config mismatch")
        actor = restore(selected, data, restored, scorer, cutoffs, binary, args.device)
        rows, _ = rollout(data, predictor, scorer, cutoffs, norm, actor, binary,
            candidate=config["candidate"])
        original = pd.read_parquet(Path(args.checkpoint).parent / "selected_fit.parquet").to_dict("records")
        if len(rows) != len(original) or [signature(r) for r in rows] != [signature(r) for r in original]:
            raise ValueError("Cold frozen GRPO FIT service trace differs")
        output = Path(args.out_dir)
        output.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(rows).to_parquet(output / "frozen_fit.parquet", index=False)
        evidence.update(weights_updated=False, frozen_match=True, metrics=outcome(rows),
            checkpoint_sha256=file_hash(args.checkpoint), elapsed_s=time.perf_counter() - began)
        (output / "summary.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, indent=2), flush=True)
        return evidence
    report = finetune(data, restored, scorer, cutoffs, binary, actor, config,
        args.out_dir, args.device, method=args.method)
    evidence.update(training=report, elapsed_s=time.perf_counter() - began)
    Path(args.out_dir, "summary.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--components", required=True)
    parser.add_argument("--warmstart", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--method", choices=("exact", "legacy"), default="exact")
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--out-dir")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    if not args.preflight_only and not args.out_dir:
        parser.error("--out-dir is required")
    if args.evaluate_only and not args.checkpoint:
        parser.error("--checkpoint is required for frozen evaluation")
    run(args)


if __name__ == "__main__":
    main()
