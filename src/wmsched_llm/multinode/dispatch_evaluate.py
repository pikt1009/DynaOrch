"""Frozen historical internal CHECK, separate from training; never selects a policy."""
import argparse
import copy
import json
from pathlib import Path
import time

import pandas as pd
import torch

from .alignment import file_hash, reference_rollout, _plain
from .dispatch_context import frozen_context
from .full_dispatch import rollout
from .full_dispatch_train import restore, binding
from .full_dispatch_experiment import compare, effect_gate
from .probe_risk_opportunity import signature
from .probe_risk_transfer_run import annotate, describe
from .session import digest


def run(args):
    began = time.perf_counter()
    torch.set_num_threads(4)
    context = frozen_context(args)
    bundle, check, restored = context["bundle"], context["check"], context["restored"]
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if set(saved["training_keys"]) != set(map(tuple, bundle["fit_keys"])):
        raise ValueError("Evaluated policy training identities mismatch")
    if any(saved["config"][k] != context["saved"]["config"][k]
            for k in ("seed", "hidden_dim", "head_variant", "candidate")):
        raise ValueError("Evaluated policy architecture/partition mismatch")
    scorer, cutoffs, binary = context["scorer"], context["cutoffs"], context["binary"]
    policies = {"warmstart": context["saved"], "policy": saved}
    actors = {name: restore(model, check, restored, scorer, cutoffs, binary, args.device).requires_grad_(False)
        for name, model in policies.items()}
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=False)
    traces = {"quality_first": reference_rollout(check, check["episodes"]["train"])}
    for name, actor in actors.items():
        before = digest(_plain(actor.state_dict()))
        rows, _ = rollout(check, restored["predictor"], scorer, cutoffs, restored["normalizer"],
            actor, binary, candidate=saved["config"]["candidate"])
        repeated, _ = rollout(check, restored["predictor"], scorer, cutoffs, restored["normalizer"],
            actor, binary, candidate=saved["config"]["candidate"])
        if (len(rows) != len(repeated) or [signature(r) for r in rows] != [signature(r) for r in repeated]
                or digest(_plain(actor.state_dict())) != before):
            raise ValueError("Frozen CHECK weights/service trace changed")
        traces[name] = rows
    expected = set(map(tuple, bundle["check_keys"]))
    if any({(r["dataset"], r["request_id"]) for r in rows} != expected for rows in traces.values()):
        raise ValueError("Frozen CHECK identities do not match the bound check partition")
    comparisons = {name: compare(traces["policy"], traces[name]) for name in ("quality_first", "warmstart")}
    for name, rows in traces.items():
        pd.DataFrame(rows).to_parquet(output / (name + ".parquet"), index=False)
    report = dict(protocol="dispatch_frozen_historical_check_v1", scope="historical_internal_check",
        training_seed=saved["config"].get("training_seed", saved["config"]["seed"]),
        partition_seed=bundle["seed"], weights_updated=False, frozen_match=True,
        checkpoint_sha256=file_hash(args.checkpoint), warmstart_sha256=file_hash(args.warmstart),
        inputs_sha256=file_hash(args.inputs), components_sha256=file_hash(args.components),
        binary_checkpoint_sha256=file_hash(Path(args.warmstart).with_name("binary.pt")),
        metrics={name: describe(annotate(rows)) for name, rows in traces.items()},
        service_trace_sha256={name: digest(_plain([signature(row) for row in rows])) for name, rows in traces.items()},
        comparisons=comparisons, gates={name: effect_gate(value) for name, value in comparisons.items()},
        external_scored=False, reserved_scored=False, paper_qualified=False,
        elapsed_s=time.perf_counter() - began,
        limitations=["historically used internal CHECK; not fresh blind test", "no fitting or selection in evaluation",
            "request-cluster intervals conditional on fitted policy and realized queues", "fixed logical residency"])
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "components", "warmstart", "checkpoint", "out-dir"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
