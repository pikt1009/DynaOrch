"""Run a validated profile-driven experiment from a resolved YAML configuration."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

from wmsched_llm.evaluation.manifest import build_manifest
from wmsched_llm.evaluation.runner import ExperimentConfig, ExperimentRunner


REQUIRED = {
    "method_name", "router_factory", "dataset_name", "dataset_path", "workload_scenario",
    "num_requests", "model_pool", "hardware_profiles", "output_dir", "outcomes_path",
}


def load_symbol(dotted_path: str):
    module_name, symbol_name = dotted_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = sorted(REQUIRED.difference(config or {}))
    if missing:
        raise ValueError(f"Experiment config is missing fields: {', '.join(missing)}")
    for field in ("dataset_path", "hardware_profiles", "outcomes_path"):
        artifact = Path(config[field])
        if not artifact.is_file():
            raise FileNotFoundError(f"{field}: {artifact}")
    return config


def load_outcome_evaluator(path: Path):
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    required = {"request_id", "instance_key", "task_score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Outcome table is missing fields: {sorted(missing)}")
    lookup = {
        (str(row.request_id), str(row.instance_key)): float(row.task_score)
        for row in frame.itertuples(index=False)
    }

    def evaluator(event, instance_key):
        key = (event.request_id, instance_key)
        if key not in lookup:
            raise KeyError(f"No real task outcome for {key}")
        return lookup[key]

    return evaluator


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args(argv)
    raw = load_config(args.config)
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("--max-samples must be positive")
        raw["num_requests"] = min(int(raw["num_requests"]), args.max_samples)
    if args.validate_only:
        print("configuration: valid")
        return 0

    factory = load_symbol(raw["router_factory"])
    config = ExperimentConfig(
        method_name=raw["method_name"],
        method_config=raw.get("method_config", {}),
        dataset_name=raw["dataset_name"],
        dataset_path=Path(raw["dataset_path"]),
        workload_scenario=raw["workload_scenario"],
        num_requests=int(raw["num_requests"]),
        model_pool=list(raw["model_pool"]),
        hardware_profiles=Path(raw["hardware_profiles"]),
        output_dir=Path(raw["output_dir"]),
        seed=int(raw.get("seed", 2026)),
        measurement_mode=raw.get("measurement_mode", "profile_driven"),
        quality_threshold=float(raw.get("quality_threshold", 0.7)),
    )
    result = ExperimentRunner(
        config, factory, load_outcome_evaluator(Path(raw["outcomes_path"]))
    ).run()
    manifest = build_manifest(
        [args.config, config.dataset_path, config.hardware_profiles, Path(raw["outcomes_path"])],
        command=sys.argv,
        seed=config.seed,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(result.metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
