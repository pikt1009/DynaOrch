"""Build auditable request-difficulty labels from real model outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd


GROUP_COLUMNS = ["dataset", "split", "request_id"]
REQUIRED_COLUMNS = {
    *GROUP_COLUMNS,
    "instance_key",
    "model_id",
    "quantization",
    "task_score",
}
EXPECTED_LEVELS = (0, 1, 2, 3)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_reference_levels(model_pool_path: Path) -> dict[tuple[str, str], int]:
    """Load the four reference-model capability levels from model_pool.yaml."""
    import yaml

    if not model_pool_path.is_file():
        raise FileNotFoundError(model_pool_path)
    config = yaml.safe_load(model_pool_path.read_text(encoding="utf-8")) or {}
    candidates = config.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("model pool must contain a candidates list")

    references: dict[tuple[str, str], int] = {}
    levels: list[int] = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or "level" not in candidate:
            raise ValueError("each model-pool candidate must declare a level")
        level = int(candidate["level"])
        reference = candidate.get("reference")
        if not isinstance(reference, dict):
            raise ValueError(f"capability level {level} is missing its reference model")
        key = (
            str(reference.get("repo_id", "")).strip(),
            str(reference.get("quantization", "")).strip().lower(),
        )
        if not all(key):
            raise ValueError(f"capability level {level} has an incomplete reference model")
        if key in references:
            raise ValueError(f"duplicate reference model in model pool: {key}")
        references[key] = level
        levels.append(level)

    if sorted(levels) != list(EXPECTED_LEVELS):
        raise ValueError(f"reference levels must be exactly {list(EXPECTED_LEVELS)}")
    return references


def build_difficulty_labels(
    outcomes: pd.DataFrame,
    reference_levels: Mapping[tuple[str, str], int],
    *,
    pass_threshold: float = 1.0,
) -> pd.DataFrame:
    """Assign the minimum passing reference level, or bot when all levels fail."""
    if not math.isfinite(pass_threshold) or not 0.0 <= pass_threshold <= 1.0:
        raise ValueError("pass_threshold must be finite and in [0, 1]")
    missing_columns = REQUIRED_COLUMNS.difference(outcomes.columns)
    if missing_columns:
        raise ValueError(f"outcomes are missing columns: {sorted(missing_columns)}")
    if not reference_levels:
        raise ValueError("reference_levels cannot be empty")
    configured_levels = sorted(set(reference_levels.values()))
    if configured_levels != list(EXPECTED_LEVELS):
        raise ValueError(f"reference levels must be exactly {list(EXPECTED_LEVELS)}")

    frame = outcomes.copy()
    scores = pd.to_numeric(frame["task_score"], errors="coerce")
    if scores.isna().any() or not scores.map(math.isfinite).all():
        raise ValueError("all outcomes must contain a finite task_score")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError("task_score must be in [0, 1]")
    frame["task_score"] = scores.astype(float)
    frame["_reference_level"] = [
        reference_levels.get((str(model), str(quantization).lower()))
        for model, quantization in zip(frame["model_id"], frame["quantization"])
    ]
    references = frame[frame["_reference_level"].notna()].copy()
    if references.empty:
        raise ValueError("outcomes contain no configured reference models")
    references["_reference_level"] = references["_reference_level"].astype(int)

    duplicate_columns = [*GROUP_COLUMNS, "_reference_level"]
    duplicates = references.duplicated(duplicate_columns, keep=False)
    if duplicates.any():
        examples = references.loc[duplicates, duplicate_columns].head(5).to_dict("records")
        raise ValueError(f"duplicate reference outcomes: {examples}")

    records: list[dict] = []
    for key, group in references.groupby(GROUP_COLUMNS, sort=True, dropna=False):
        by_level = group.set_index("_reference_level")["task_score"].to_dict()
        missing_levels = sorted(set(EXPECTED_LEVELS).difference(by_level))
        if missing_levels:
            identity = dict(zip(GROUP_COLUMNS, key))
            raise ValueError(
                f"request {identity} is missing reference levels: {missing_levels}"
            )

        quality = [float(by_level[level]) for level in EXPECTED_LEVELS]
        passed = [score >= pass_threshold for score in quality]
        true_level = next(
            (level for level, did_pass in zip(EXPECTED_LEVELS, passed) if did_pass),
            -1,
        )
        monotonic_violation = any(
            passed[lower] and not passed[higher]
            for lower in EXPECTED_LEVELS
            for higher in EXPECTED_LEVELS
            if lower < higher
        )
        record = {
            **dict(zip(GROUP_COLUMNS, key)),
            "true_level": true_level,
            "label": "bot" if true_level == -1 else f"level_{true_level}",
            "is_bot": true_level == -1,
            "monotonic_violation": monotonic_violation,
            "pass_threshold": float(pass_threshold),
        }
        for level, score, did_pass in zip(EXPECTED_LEVELS, quality, passed):
            record[f"quality_level_{level}"] = score
            record[f"passed_level_{level}"] = did_pass
        records.append(record)

    if not records:
        raise ValueError("no difficulty labels were generated")
    return pd.DataFrame.from_records(records).sort_values(GROUP_COLUMNS).reset_index(drop=True)


def _write_atomic(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(output_path)


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    outcome_paths = [Path(path) for path in args.outcomes]
    for path in outcome_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    output_path = Path(args.out)
    summary_path = output_path.with_suffix(".summary.json")
    if not args.overwrite and (output_path.exists() or summary_path.exists()):
        raise FileExistsError("difficulty output already exists; pass --overwrite to replace it")

    frames = [pd.read_parquet(path) for path in outcome_paths]
    labels = build_difficulty_labels(
        pd.concat(frames, ignore_index=True),
        load_reference_levels(Path(args.model_pool)),
        pass_threshold=args.pass_threshold,
    )
    _write_atomic(labels, output_path)

    label_counts = labels["label"].value_counts().sort_index()
    dataset_counts = labels.groupby(["dataset", "label"]).size()
    summary = {
        "schema_version": "1.0",
        "pass_threshold": float(args.pass_threshold),
        "request_count": int(len(labels)),
        "label_counts": {str(key): int(value) for key, value in label_counts.items()},
        "dataset_label_counts": {
            f"{dataset}:{label}": int(value)
            for (dataset, label), value in dataset_counts.items()
        },
        "bot_count": int(labels["is_bot"].sum()),
        "monotonic_violation_count": int(labels["monotonic_violation"].sum()),
        "sources": [
            {"path": str(path), "sha256": _sha256(path)} for path in outcome_paths
        ],
        "model_pool": {
            "path": str(Path(args.model_pool)),
            "sha256": _sha256(Path(args.model_pool)),
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path, summary_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build request-difficulty labels from real reference-model outcomes"
    )
    parser.add_argument("--outcomes", nargs="+", required=True)
    parser.add_argument("--model-pool", default="configs/model_pool.yaml")
    parser.add_argument("--pass-threshold", type=float, default=1.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    output, summary = run(build_parser().parse_args())
    print(f"Saved difficulty labels: {output}")
    print(f"Saved difficulty summary: {summary}")


if __name__ == "__main__":
    main()
