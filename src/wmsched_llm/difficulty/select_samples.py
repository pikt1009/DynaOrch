"""Select auditable hard and uncertain requests for another labeling round."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..evaluation.generate_outcomes import build_task_prompt, load_jsonl


LABEL_NAMES = ("level_0", "level_1", "level_2", "level_3", "bot")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_candidate_ids(
    candidates: pd.DataFrame,
    *,
    count: int,
    high_fraction: float,
    uncertain_fraction: float,
    random_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Choose non-overlapping high, uncertain, and random request strata."""
    required = {"request_id", "predicted_index", "uncertainty"}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"Candidate table is missing columns: {sorted(missing)}")
    fractions = (high_fraction, uncertain_fraction, random_fraction)
    if any(value < 0 for value in fractions) or not math.isclose(
        sum(fractions), 1.0, abs_tol=1e-9
    ):
        raise ValueError("Sampling fractions must be non-negative and sum to 1")
    if count <= 0:
        raise ValueError("count must be positive")
    if count > len(candidates):
        raise ValueError(f"Requested {count} samples from only {len(candidates)} candidates")
    if candidates["request_id"].astype(str).duplicated().any():
        raise ValueError("Candidate request ids must be unique")

    working = candidates.copy()
    working["request_id"] = working["request_id"].astype(str)
    working["predicted_index"] = pd.to_numeric(
        working["predicted_index"], errors="raise"
    ).astype(int)
    working["uncertainty"] = pd.to_numeric(
        working["uncertainty"], errors="raise"
    ).astype(float)
    if not np.isfinite(working["uncertainty"]).all():
        raise ValueError("Candidate uncertainty must be finite")

    high_quota = int(round(count * high_fraction))
    uncertain_quota = int(round(count * uncertain_fraction))
    if high_quota + uncertain_quota > count:
        uncertain_quota = count - high_quota

    selected_parts: list[pd.DataFrame] = []
    selected_ids: set[str] = set()

    high_pool = working.loc[working["predicted_index"] >= 2].sort_values(
        ["predicted_index", "uncertainty", "request_id"],
        ascending=[False, False, True],
        kind="stable",
    )
    high = high_pool.head(high_quota).copy()
    high["selection_reason"] = "predicted_high"
    selected_parts.append(high)
    selected_ids.update(high["request_id"])

    remaining = working.loc[~working["request_id"].isin(selected_ids)]
    uncertain = remaining.sort_values(
        ["uncertainty", "request_id"], ascending=[False, True], kind="stable"
    ).head(uncertain_quota).copy()
    uncertain["selection_reason"] = "uncertain"
    selected_parts.append(uncertain)
    selected_ids.update(uncertain["request_id"])

    remaining = working.loc[~working["request_id"].isin(selected_ids)]
    random_count = count - len(selected_ids)
    if random_count:
        rng = np.random.default_rng(seed)
        positions = rng.choice(len(remaining), size=random_count, replace=False)
        random_rows = remaining.iloc[np.sort(positions)].copy()
        random_rows["selection_reason"] = "random"
        selected_parts.append(random_rows)

    selected = pd.concat(selected_parts, ignore_index=True)
    if len(selected) != count or selected["request_id"].duplicated().any():
        raise RuntimeError("Sampling failed to produce the requested unique count")
    return selected


def _load_excluded_ids(
    paths: Sequence[Path], dataset: str, split: str
) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        if "request_id" not in frame:
            raise ValueError(f"Difficulty labels have no request_id column: {path}")
        if "dataset" in frame:
            frame = frame.loc[frame["dataset"].astype(str) == dataset]
        if "split" in frame:
            frame = frame.loc[frame["split"].astype(str) == split]
        excluded.update(frame["request_id"].astype(str))
    return excluded


def _resolve_embedding_path(model_lock: Path) -> tuple[str, dict[str, Any]]:
    if not model_lock.is_file():
        raise FileNotFoundError(model_lock)
    lock = json.loads(model_lock.read_text(encoding="utf-8"))
    embedding = lock.get("support_models", {}).get("embedding")
    if not isinstance(embedding, dict):
        raise ValueError("Model lock has no embedding support model")
    local_path = Path(str(embedding.get("local_path", "")))
    if not local_path.is_dir():
        raise FileNotFoundError(local_path)
    return str(local_path), lock


def _token_counts(prompts: Sequence[str], lock: dict[str, Any]) -> list[int]:
    from transformers import AutoTokenizer

    reference = next(
        (
            item
            for item in lock.get("candidates", [])
            if int(item.get("level", -1)) == 0
            and str(item.get("variant", "")) == "reference"
            and item.get("status") == "available"
        ),
        None,
    )
    if reference is None:
        raise ValueError("Model lock has no available level-0 reference tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        str(reference["local_path"]), local_files_only=True
    )
    encoded = tokenizer(list(prompts), add_special_tokens=True, truncation=False)
    return [len(token_ids) for token_ids in encoded["input_ids"]]


def score_candidates(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    import torch
    from .estimator import (
        DifficultyEstimator,
        ordinal_logits_to_class_probabilities,
        ordinal_logits_to_predictions,
    )

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    samples = load_jsonl(
        Path(args.data_root) / args.dataset / f"{args.split}.jsonl"
    )
    excluded = _load_excluded_ids(
        [Path(path) for path in args.exclude_labels], args.dataset, args.split
    )
    samples = [sample for sample in samples if str(sample["id"]) not in excluded]
    if len(samples) < args.count:
        raise ValueError(
            f"Only {len(samples)} unlabeled samples remain after excluding {len(excluded)} ids"
        )

    embedding_path, lock = _resolve_embedding_path(Path(args.model_lock))
    estimator = DifficultyEstimator(
        embedding_model_name=embedding_path,
        classifier_checkpoint=checkpoint_path,
        device=args.device,
        mode="experimental",
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    output_priors = checkpoint.get("output_token_priors", {})
    if args.dataset not in output_priors:
        raise ValueError(f"Checkpoint has no output-token prior for {args.dataset}")

    prompts = [build_task_prompt(args.dataset, sample) for sample in samples]
    input_tokens = _token_counts(prompts, lock)
    embeddings = estimator.embedding_model.encode(
        prompts,
        batch_size=args.batch_size,
        convert_to_tensor=True,
        show_progress_bar=True,
        device=args.device,
    ).to(args.device)
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
    task_code = 0.0 if args.dataset == "gsm8k" else 1.0
    task_types = torch.full((len(samples), 1), task_code, device=args.device)
    input_lengths = torch.tensor(
        input_tokens, dtype=torch.float32, device=args.device
    ).unsqueeze(1)
    input_lengths = (input_lengths / estimator.length_normalization_max).clamp(max=1.0)
    output_lengths = torch.full(
        (len(samples), 1),
        float(output_priors[args.dataset]) / estimator.length_normalization_max,
        device=args.device,
    ).clamp(max=1.0)

    estimator.classifier.eval()
    with torch.no_grad():
        raw_logits = estimator.classifier(
            embeddings, task_types, input_lengths, output_lengths
        )
        if estimator.classifier_type == "ordinal":
            probabilities = ordinal_logits_to_class_probabilities(
                raw_logits / estimator.calibration_temperature
            )
            predictions = ordinal_logits_to_predictions(
                raw_logits,
                torch.tensor(estimator.decision_thresholds, device=args.device),
            )
        else:
            probabilities = estimator.class_probabilities(
                raw_logits / estimator.calibration_temperature, task_types)
            predictions = probabilities.argmax(dim=1)

    probability_array = probabilities.cpu().numpy()
    uncertainty = -np.sum(
        probability_array * np.log(np.clip(probability_array, 1e-12, 1.0)), axis=1
    ) / math.log(len(LABEL_NAMES))
    frame = pd.DataFrame(
        {
            "request_id": [str(sample["id"]) for sample in samples],
            "predicted_index": predictions.cpu().numpy().astype(int),
            "predicted_label": [LABEL_NAMES[index] for index in predictions.cpu().tolist()],
            "confidence": probability_array.max(axis=1),
            "uncertainty": uncertainty,
            "input_tokens": input_tokens,
        }
    )
    for index, label in enumerate(LABEL_NAMES):
        frame[f"prob_{label}"] = probability_array[:, index]
    metadata = {
        "source_sample_count": len(samples) + len(excluded),
        "excluded_count": len(excluded),
        "candidate_count": len(samples),
    }
    return frame, metadata


def run(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    candidates, metadata = score_candidates(args)
    selected = select_candidate_ids(
        candidates,
        count=args.count,
        high_fraction=args.high_fraction,
        uncertain_fraction=args.uncertain_fraction,
        random_fraction=args.random_fraction,
        seed=args.seed,
    )
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(selected["request_id"].tolist()) + "\n", encoding="utf-8"
    )
    table_path = output_path.with_suffix(".selection.parquet")
    selected.to_parquet(table_path, index=False)
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest = {
        "schema_version": "1.0",
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "requested_count": args.count,
        "fractions": {
            "predicted_high": args.high_fraction,
            "uncertain": args.uncertain_fraction,
            "random": args.random_fraction,
        },
        **metadata,
        "selected_count": len(selected),
        "selection_reason_counts": {
            str(key): int(value)
            for key, value in selected["selection_reason"].value_counts().items()
        },
        "predicted_label_counts": {
            str(key): int(value)
            for key, value in selected["predicted_label"].value_counts().items()
        },
        "inputs": [
            {"path": str(Path(args.checkpoint)), "sha256": _sha256(Path(args.checkpoint))},
            {"path": str(Path(args.model_lock)), "sha256": _sha256(Path(args.model_lock))},
            *[
                {"path": str(Path(path)), "sha256": _sha256(Path(path))}
                for path in args.exclude_labels
            ],
        ],
        "outputs": {
            "request_ids": str(output_path),
            "selection_table": str(table_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output_path, table_path, manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select hard and uncertain requests for real outcome generation"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-lock", default="models/model_lock.json")
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--dataset", choices=("gsm8k", "mbpp"), default="gsm8k")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--exclude-labels", nargs="+", required=True)
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--high-fraction", type=float, default=0.5)
    parser.add_argument("--uncertain-fraction", type=float, default=0.3)
    parser.add_argument("--random-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", required=True)
    return parser


def main() -> None:
    output, table, manifest = run(build_parser().parse_args())
    print(f"Saved request ids: {output}")
    print(f"Saved selection table: {table}")
    print(f"Saved selection manifest: {manifest}")


if __name__ == "__main__":
    main()
