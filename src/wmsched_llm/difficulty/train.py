"""Train and calibrate the stage-1 request difficulty classifier."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..evaluation.generate_outcomes import build_task_prompt


LABEL_NAMES = ("level_0", "level_1", "level_2", "level_3", "bot")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABEL_NAMES)}
RECORD_KEY = ["dataset", "split", "request_id"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_outcome_paths(
    labels_path: Path, explicit_paths: Sequence[str | Path] | None
) -> list[Path]:
    """Resolve outcome files explicitly or from the label-builder summary."""
    if explicit_paths:
        paths = [Path(path) for path in explicit_paths]
    else:
        summary_path = labels_path.with_suffix(".summary.json")
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"Missing {summary_path}; pass outcome paths explicitly"
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sources = summary.get("sources", [])
        paths = [Path(source["path"]) for source in sources if source.get("path")]
    if not paths:
        raise ValueError(f"No outcome sources were resolved for {labels_path}")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing outcome files: {missing}")
    return paths


def _load_processed_split(data_root: Path, dataset: str, split: str) -> dict[str, dict]:
    path = data_root / dataset / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    records: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        request_id = str(sample.get("id", ""))
        if not request_id:
            raise ValueError(f"Processed sample has no id: {path}")
        if request_id in records:
            raise ValueError(f"Duplicate processed request {request_id}: {path}")
        records[request_id] = sample
    return records


def build_training_records(
    labels: pd.DataFrame,
    outcomes: pd.DataFrame,
    data_root: Path,
    *,
    output_token_priors: Mapping[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join auditable labels to prompts and online-available length features.

    Output-token priors are estimated only when they are not supplied. The caller
    must estimate them from training outcomes and reuse them for validation/test.
    """
    required_labels = {*RECORD_KEY, "label"}
    required_outcomes = {*RECORD_KEY, "input_tokens", "output_tokens"}
    missing_labels = required_labels.difference(labels.columns)
    missing_outcomes = required_outcomes.difference(outcomes.columns)
    if missing_labels:
        raise ValueError(f"Labels are missing columns: {sorted(missing_labels)}")
    if missing_outcomes:
        raise ValueError(f"Outcomes are missing columns: {sorted(missing_outcomes)}")
    if labels.duplicated(RECORD_KEY).any():
        raise ValueError("Difficulty labels contain duplicate requests")
    unknown = sorted(set(labels["label"]).difference(LABEL_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown difficulty labels: {unknown}")

    outcome_frame = outcomes.copy()
    for column in ("input_tokens", "output_tokens"):
        outcome_frame[column] = pd.to_numeric(outcome_frame[column], errors="coerce")
        if outcome_frame[column].isna().any():
            raise ValueError(f"Outcomes contain non-numeric {column}")
    request_lengths = (
        outcome_frame.groupby(RECORD_KEY, as_index=False)
        .agg(input_tokens=("input_tokens", "median"), output_tokens=("output_tokens", "median"))
    )
    request_lengths["input_tokens"] = request_lengths["input_tokens"].round().astype(int)
    request_lengths["output_tokens"] = request_lengths["output_tokens"].round().astype(int)
    if (request_lengths["input_tokens"] <= 0).any():
        raise ValueError("All request input-token counts must be positive")
    if (request_lengths["output_tokens"] < 0).any():
        raise ValueError("Request output-token counts must be non-negative")

    datasets = sorted(str(value) for value in labels["dataset"].unique())
    if output_token_priors is None:
        priors = {
            dataset: max(
                1,
                int(
                    round(
                        request_lengths.loc[
                            request_lengths["dataset"] == dataset, "output_tokens"
                        ].median()
                    )
                ),
            )
            for dataset in datasets
        }
    else:
        priors = {str(key): int(value) for key, value in output_token_priors.items()}
        missing_priors = sorted(set(datasets).difference(priors))
        if missing_priors:
            raise ValueError(f"Missing output-token priors for: {missing_priors}")
        if any(value <= 0 for value in priors.values()):
            raise ValueError("Output-token priors must be positive")

    merged = labels.merge(
        request_lengths.drop(columns=["output_tokens"]),
        on=RECORD_KEY,
        how="left",
        validate="one_to_one",
    )
    if merged["input_tokens"].isna().any():
        missing = merged.loc[merged["input_tokens"].isna(), RECORD_KEY].head(5)
        raise ValueError(f"Labels are missing matching outcomes: {missing.to_dict('records')}")

    split_cache: dict[tuple[str, str], dict[str, dict]] = {}
    records: list[dict[str, Any]] = []
    missing_processed: list[dict[str, str]] = []
    for row in merged.to_dict("records"):
        dataset = str(row["dataset"])
        split = str(row["split"])
        request_id = str(row["request_id"])
        key = (dataset, split)
        if key not in split_cache:
            split_cache[key] = _load_processed_split(data_root, dataset, split)
        sample = split_cache[key].get(request_id)
        if sample is None:
            missing_processed.append(
                {"dataset": dataset, "split": split, "request_id": request_id}
            )
            continue
        if dataset == "gsm8k":
            task_type_code = 0
        elif dataset == "mbpp":
            task_type_code = 1
        else:
            raise ValueError(f"Unsupported difficulty-training dataset: {dataset}")
        records.append(
            {
                "dataset": dataset,
                "split": split,
                "request_id": request_id,
                "prompt": build_task_prompt(dataset, sample),
                "task_type_code": task_type_code,
                "input_tokens": int(row["input_tokens"]),
                "predicted_output_tokens": priors[dataset],
                "label": str(row["label"]),
                "label_index": LABEL_TO_INDEX[str(row["label"])],
                "monotonic_violation": bool(row.get("monotonic_violation", False)),
                "passed_level_0": float(row.get("passed_level_0", 0.0)),
                "passed_level_1": float(row.get("passed_level_1", 0.0)),
                "passed_level_2": float(row.get("passed_level_2", 0.0)),
                "passed_level_3": float(row.get("passed_level_3", 0.0)),
                "is_bot": bool(row.get("is_bot", False)),
            }
        )
    if missing_processed:
        raise ValueError(
            f"Labels reference missing processed requests: {missing_processed[:5]}"
        )
    if len(records) != len(labels):
        raise ValueError("Not every label produced a training record")
    return pd.DataFrame.from_records(records), priors


def sqrt_inverse_frequency_weights(
    labels: Sequence[int] | np.ndarray, num_classes: int
) -> np.ndarray:
    """Return mean-one square-root inverse-frequency class weights."""
    values = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(values, minlength=num_classes)
    missing = np.flatnonzero(counts == 0).tolist()
    if missing:
        raise ValueError(f"Training labels are missing classes: {missing}")
    weights = np.sqrt(len(values) / (num_classes * counts.astype(np.float64)))
    return weights / weights.mean()


def inverse_frequency_weights(
    labels: Sequence[int] | np.ndarray, num_classes: int
) -> np.ndarray:
    """Return mean-one inverse-frequency weights with equal class contribution."""
    values = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(values, minlength=num_classes)
    missing = np.flatnonzero(counts == 0).tolist()
    if missing:
        raise ValueError(f"Training labels are missing classes: {missing}")
    weights = len(values) / (num_classes * counts.astype(np.float64))
    return weights / weights.mean()


def difficulty_training_loss(
    logits,
    labels,
    class_weights,
    *,
    underestimation_penalty: float,
    label_smoothing: float,
):
    """Weighted CE plus an ordinal penalty for routing below required capability."""
    import torch
    import torch.nn.functional as F

    cross_entropy = F.cross_entropy(
        logits,
        labels,
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    probabilities = F.softmax(logits, dim=1)
    levels = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
    deficit = (labels.unsqueeze(1) - levels).clamp_min(0).float().pow(2)
    ordinal_underestimation = (probabilities * deficit).sum(dim=1).mean()
    return cross_entropy + underestimation_penalty * ordinal_underestimation


def ordinal_targets(labels, num_thresholds: int = 4):
    """Encode class y as the cumulative binary targets I(y > k)."""
    import torch

    thresholds = torch.arange(num_thresholds, device=labels.device).unsqueeze(0)
    return (labels.unsqueeze(1) > thresholds).float()


def hierarchical_training_loss(logits, labels, level_weights, bot_weights,
                               *, task_codes=None, label_smoothing: float = 0.0):
    """Binary bot loss on all requests; capability CE only on non-bot requests."""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 2 or logits.shape[1] != 5:
        raise ValueError("Hierarchical difficulty logits must have shape (batch, 5)")
    is_bot = labels == 4
    if level_weights.ndim == 2 or bot_weights.ndim == 2:
        if task_codes is None:
            raise ValueError("Task-conditioned loss requires task codes")
        task_codes = task_codes.reshape(-1).long()
        level_weights = level_weights[task_codes]
        bot_weights = bot_weights[task_codes]
    else:
        level_weights = level_weights.expand(len(labels), -1)
        bot_weights = bot_weights.expand(len(labels), -1)
    rows = torch.arange(len(labels), device=labels.device)
    weights = bot_weights[rows, is_bot.long()]
    bot_loss = F.binary_cross_entropy_with_logits(logits[:, 4], is_bot.float(), reduction="none")
    bot_loss = (bot_loss * weights).sum() / weights.sum().clamp_min(1e-12)
    ordinary = ~is_bot
    if not ordinary.any():
        return bot_loss + logits[:, :4].sum() * 0.0
    weights = level_weights[rows[ordinary], labels[ordinary]]
    level_loss = F.cross_entropy(logits[ordinary, :4], labels[ordinary],
                                 label_smoothing=label_smoothing, reduction="none")
    level_loss = (level_loss * weights).sum() / weights.sum().clamp_min(1e-12)
    return bot_loss + level_loss


def multi_label_hierarchical_loss(
    logits,
    labels,
    passed_targets,
    level_weights,
    bot_weights,
    *,
    task_codes=None,
    label_smoothing: float = 0.0,
    auxiliary_weight: float = 1.0,
):
    """Categorical difficulty plus independent observed reference-model successes."""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 2 or logits.shape[1] != 9:
        raise ValueError("Multilabel logits must have shape (batch, 9)")
    if passed_targets.shape != (len(labels), 4):
        raise ValueError("passed_targets must have shape (batch, 4)")

    if not torch.isfinite(passed_targets).all() or not ((passed_targets == 0) | (passed_targets == 1)).all():
        raise ValueError("Multilabel success targets must be finite binary values")
    if not math.isfinite(auxiliary_weight) or auxiliary_weight <= 0:
        raise ValueError("Multilabel auxiliary weight must be finite and positive")
    main_loss = hierarchical_training_loss(
        logits[:, :5], labels, level_weights, bot_weights,
        task_codes=task_codes, label_smoothing=label_smoothing)
    # All-failure requests are essential negative examples for all four models.
    auxiliary_loss = F.binary_cross_entropy_with_logits(logits[:, 5:], passed_targets)
    return main_loss + auxiliary_weight * auxiliary_loss


def validate_multilabel_targets(labels: pd.DataFrame) -> None:
    columns = [f"passed_level_{k}" for k in range(4)]
    if not set(columns + ["label"]).issubset(labels.columns):
        raise ValueError("Multilabel labels require label and passed_level_0..3; regenerate labels from existing outcomes")
    values = labels[columns]
    if values.isna().any().any() or not values.isin([0, 1]).all().all():
        raise ValueError("Multilabel success targets must be finite binary values")
    passed = values.to_numpy(dtype=bool)
    bot = ~passed.any(axis=1)
    indices = np.where(bot, 4, passed.argmax(axis=1))
    if not np.array_equal(labels["label"].to_numpy(), np.asarray(LABEL_NAMES)[indices]):
        raise ValueError("Multilabel minimum-success labels contradict observed passed_level flags")
    if "is_bot" in labels:
        flags = labels["is_bot"]
        if (flags.isna().any() or not flags.isin([0, 1]).all()
                or not np.array_equal(flags.to_numpy(dtype=bool), bot)):
            raise ValueError("Multilabel is_bot flags contradict observed successes")


def hierarchical_class_weights(labels: np.ndarray, task_codes: np.ndarray,
                               strategy: str) -> tuple[np.ndarray, np.ndarray]:
    """Estimate separate task/head weights using training labels only."""
    level_weights = np.ones((2, 4), dtype=np.float32)
    bot_weights = np.ones((2, 2), dtype=np.float32)
    for task in range(2):
        values = labels[task_codes == task]
        if not len(values):
            raise ValueError("Hierarchical training requires both math and code requests")
        for targets, num_classes, destination in (
            (values[values < 4], 4, level_weights[task]),
            ((values == 4).astype(int), 2, bot_weights[task]),
        ):
            counts = np.bincount(targets, minlength=num_classes).astype(float)
            observed = counts > 0
            if not observed.any():
                continue
            weights = len(targets) / (num_classes * np.maximum(counts, 1.0))
            if strategy == "sqrt_inverse_frequency":
                weights = np.sqrt(weights)
            elif strategy != "inverse_frequency":
                raise ValueError("Unsupported class-weighting strategy")
            weights /= weights[observed].mean()
            destination[observed] = weights[observed]
    return level_weights, bot_weights


def ordinal_positive_weights(
    labels: Sequence[int] | np.ndarray, num_thresholds: int = 4
) -> np.ndarray:
    """Balance positive/negative examples independently at each threshold."""
    values = np.asarray(labels, dtype=np.int64)
    targets = values[:, None] > np.arange(num_thresholds)[None, :]
    positive = targets.sum(axis=0).astype(np.float64)
    negative = len(values) - positive
    if (positive == 0).any() or (negative == 0).any():
        raise ValueError("Every ordinal threshold needs positive and negative examples")
    return negative / positive


def ordinal_training_loss(
    logits,
    labels,
    positive_weights,
    *,
    target_smoothing: float = 0.0,
):
    """Balanced cumulative binary cross-entropy for ordered difficulty labels."""
    import torch.nn.functional as F

    targets = ordinal_targets(labels, logits.shape[1])
    if target_smoothing:
        targets = targets * (1.0 - target_smoothing) + 0.5 * target_smoothing
    return F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=positive_weights,
    )


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _ordinal_probabilities(
    logits: np.ndarray, temperature: float = 1.0
) -> np.ndarray:
    scaled = np.clip(logits / temperature, -60.0, 60.0)
    cumulative = 1.0 / (1.0 + np.exp(-scaled))
    cumulative = np.minimum.accumulate(cumulative, axis=1)
    probabilities = np.concatenate(
        [
            1.0 - cumulative[:, :1],
            cumulative[:, :-1] - cumulative[:, 1:],
            cumulative[:, -1:],
        ],
        axis=1,
    )
    probabilities = np.clip(probabilities, 0.0, None)
    return probabilities / np.clip(probabilities.sum(axis=1, keepdims=True), 1e-12, None)


def _class_probabilities(
    logits: np.ndarray, temperature: float, classifier_type: str,
    calibration_method: str = "head_temperature",
) -> np.ndarray:
    if classifier_type == "ordinal":
        return _ordinal_probabilities(logits, temperature)
    if classifier_type == "softmax":
        return _softmax(logits, temperature)
    if classifier_type == "multilabel":
        import torch
        from .estimator import multilabel_logits_to_class_probabilities
        return multilabel_logits_to_class_probabilities(
            torch.as_tensor(logits, dtype=torch.float64), temperature,
            "joint_log_probability").numpy()
    if classifier_type == "hierarchical":
        import torch
        from .estimator import calibrated_hierarchical_probabilities

        return calibrated_hierarchical_probabilities(
            torch.as_tensor(logits, dtype=torch.float64), temperature, calibration_method
        ).numpy()
    raise ValueError(f"Unsupported classifier type: {classifier_type}")


def _decode_ordinal_logits(
    logits: np.ndarray, decision_thresholds: np.ndarray | Sequence[float] | None = None
) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError("Ordinal difficulty logits must have shape (batch, 4)")
    thresholds = (
        np.zeros(4, dtype=np.float64)
        if decision_thresholds is None
        else np.asarray(decision_thresholds, dtype=np.float64)
    )
    if thresholds.shape != (4,):
        raise ValueError("Ordinal decision thresholds must have shape (4,)")
    crossings = (logits > thresholds[None, :]).astype(np.int64)
    return np.cumprod(crossings, axis=1).sum(axis=1)


def _decision_score(
    labels: np.ndarray,
    predictions: np.ndarray,
    severe_underestimation_penalty: float,
    max_severe_underestimation_rate: float | None = None,
) -> tuple[float, float, float, float]:
    f1_values = []
    for class_index in range(len(LABEL_NAMES)):
        true_positive = int(
            ((labels == class_index) & (predictions == class_index)).sum()
        )
        false_positive = int(
            ((labels != class_index) & (predictions == class_index)).sum()
        )
        false_negative = int(
            ((labels == class_index) & (predictions != class_index)).sum()
        )
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    macro_f1 = float(np.mean(f1_values))
    severe_under = float((predictions <= labels - 2).mean())
    accuracy = float((predictions == labels).mean())
    if max_severe_underestimation_rate is not None:
        if severe_under <= max_severe_underestimation_rate:
            return 1.0, macro_f1, -severe_under, accuracy
        return 0.0, -severe_under, macro_f1, accuracy
    objective = macro_f1 - severe_underestimation_penalty * severe_under
    return objective, macro_f1, -severe_under, accuracy


def fit_ordinal_decision_thresholds(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    grid_size: int = 101,
    passes: int = 4,
    severe_underestimation_penalty: float = 0.25,
    max_severe_underestimation_rate: float | None = None,
) -> np.ndarray:
    """Fit validation-only logit thresholds for cost-aware ordinal decoding."""
    if grid_size < 3:
        raise ValueError("threshold calibration grid_size must be at least 3")
    if passes < 1:
        raise ValueError("threshold calibration passes must be positive")
    if max_severe_underestimation_rate is not None and not (
        0.0 <= max_severe_underestimation_rate <= 1.0
    ):
        raise ValueError("maximum severe underestimation rate must be in [0, 1]")
    thresholds = np.zeros(4, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, grid_size)
    candidates = [
        np.unique(np.concatenate([np.quantile(logits[:, index], quantiles), [0.0]]))
        for index in range(4)
    ]
    best_key = _decision_score(
        labels,
        _decode_ordinal_logits(logits, thresholds),
        severe_underestimation_penalty,
        max_severe_underestimation_rate,
    )
    for _ in range(passes):
        changed = False
        for index in range(4):
            selected = thresholds[index]
            selected_key = best_key
            for candidate in candidates[index]:
                trial = thresholds.copy()
                trial[index] = float(candidate)
                key = _decision_score(
                    labels,
                    _decode_ordinal_logits(logits, trial),
                    severe_underestimation_penalty,
                    max_severe_underestimation_rate,
                )
                tie_break = (*key, -abs(float(candidate)))
                selected_tie_break = (*selected_key, -abs(float(selected)))
                if tie_break > selected_tie_break:
                    selected = float(candidate)
                    selected_key = key
            if selected != thresholds[index]:
                thresholds[index] = selected
                best_key = selected_key
                changed = True
        if not changed:
            break
    return thresholds


def _negative_log_likelihood(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    classifier_type: str = "softmax",
    calibration_method: str = "head_temperature",
) -> float:
    probabilities = _class_probabilities(logits, temperature, classifier_type, calibration_method)
    selected = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(selected, 1e-12, 1.0)).mean())


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, classifier_type: str = "softmax",
    calibration_method: str = "head_temperature",
) -> float:
    """Fit one positive validation temperature; only softmax preserves rankings."""
    from scipy.optimize import minimize_scalar

    result = minimize_scalar(
        lambda log_temperature: _negative_log_likelihood(
            logits,
            labels,
            float(math.exp(log_temperature)),
            classifier_type,
            calibration_method,
        ),
        bounds=(math.log(0.05), math.log(10.0)),
        method="bounded",
    )
    if not result.success:
        raise RuntimeError(f"Temperature fitting failed: {result.message}")
    fitted = float(math.exp(result.x))
    if _negative_log_likelihood(logits, labels, fitted, classifier_type, calibration_method) > _negative_log_likelihood(
            logits, labels, 1.0, classifier_type, calibration_method):
        return 1.0
    return fitted


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, bins: int = 15
) -> float:
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = predictions == labels
    error = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        mask = (confidences > lower) & (confidences <= upper)
        if mask.any():
            error += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidences[mask].mean())
            )
    return error


def _classification_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    classifier_type: str = "softmax",
    decision_thresholds: np.ndarray | Sequence[float] | None = None,
    calibration_method: str = "head_temperature",
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    probabilities = _class_probabilities(logits, temperature, classifier_type, calibration_method)
    if classifier_type == "ordinal":
        predictions = _decode_ordinal_logits(logits, decision_thresholds)
    else:
        predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(len(LABEL_NAMES)),
        zero_division=0,
    )
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1.mean()),
        "underestimation_rate": float((predictions < labels).mean()),
        "severe_underestimation_rate": float((predictions <= labels - 2).mean()),
        "overestimation_rate": float((predictions > labels).mean()),
        "within_one_level_accuracy": float((np.abs(predictions - labels) <= 1).mean()),
        "nll": _negative_log_likelihood(
            logits, labels, temperature, classifier_type, calibration_method
        ),
        "ece": expected_calibration_error(probabilities, labels),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABEL_NAMES)
        },
    }
    if classifier_type in {"hierarchical", "multilabel"}:
        ordinary = labels < 4
        bot = labels == 4
        def rate(mask, event):
            return float(event[mask].mean()) if mask.any() else None
        metrics.update(
            metric_schema="bot_separate_v1",
            ordinary_count=int(ordinary.sum()), bot_count=int(bot.sum()),
            ordinary_severe_underestimation_rate=rate(ordinary, predictions <= labels - 2),
            ordinary_as_bot_rate=rate(ordinary, predictions == 4),
            bot_miss_rate=rate(bot, predictions != 4),
            underestimation_rate=rate(ordinary, predictions < labels),
            severe_underestimation_rate=rate(ordinary, predictions <= labels - 2),
            overestimation_rate=rate(ordinary, (predictions < 4) & (predictions > labels)),
            within_one_level_accuracy=rate(ordinary, (predictions < 4) & (np.abs(predictions - labels) <= 1)),
        )
    return metrics, probabilities, predictions


def _per_dataset_metrics(logits, labels, datasets, temperature, classifier_type,
                         decision_thresholds=None, calibration_method="head_temperature"):
    datasets = np.asarray(datasets)
    return {
        str(dataset): {
            "samples": int((datasets == dataset).sum()),
            **_classification_metrics(logits[datasets == dataset], labels[datasets == dataset],
                                      temperature, classifier_type, decision_thresholds, calibration_method)[0],
        }
        for dataset in sorted(set(datasets))
    }


def _validate_split(labels: pd.DataFrame, outcomes: pd.DataFrame, expected: str) -> None:
    if labels.empty or set(labels.get("split", [])) != {expected}:
        raise ValueError(f"Difficulty labels must contain only nonempty {expected} requests")
    if outcomes.empty or set(outcomes.get("split", [])) != {expected}:
        raise ValueError(f"Difficulty outcomes must contain only nonempty {expected} requests")


def _add_per_task_risk_caps(report, config):
    cap = float(config["threshold_max_severe_underestimation_rate"])
    for item in report["per_dataset"].values():
        rate = item["ordinary_severe_underestimation_rate"]
        item["ordinary_severe_cap"] = cap
        item["ordinary_severe_cap_satisfied"] = None if rate is None else rate <= cap
    flags = [item["ordinary_severe_cap_satisfied"] for item in report["per_dataset"].values()]
    report["per_task_ordinary_severe_caps_satisfied"] = (
        all(flags) if all(flag is not None for flag in flags) else None)


def _multilabel_report(records, logits, prediction_frame):
    import torch
    from .estimator import multilabel_success_probabilities, MULTILABEL_SCHEMA

    probabilities = multilabel_success_probabilities(torch.as_tensor(logits, dtype=torch.float64)).numpy()
    targets = records[[f"passed_level_{k}" for k in range(4)]].to_numpy(dtype=float)
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    bce = -(targets * np.log(clipped) + (1 - targets) * np.log1p(-clipped))
    for k in range(4):
        prediction_frame[f"raw_success_probability_level_{k}"] = probabilities[:, k]
        prediction_frame[f"passed_level_{k}"] = targets[:, k].astype(int)

    def summarize(mask):
        return {f"level_{k}": {
            "samples": int(mask.sum()),
            "positive_rate": float(targets[mask, k].mean()),
            "brier_score": float(((probabilities[mask, k] - targets[mask, k]) ** 2).mean()),
            "binary_cross_entropy": float(bce[mask, k].mean()),
            "binary_accuracy_at_0_5": float(((probabilities[mask, k] >= .5) == targets[mask, k]).mean()),
        } for k in range(4)}

    return {"schema": MULTILABEL_SCHEMA,
            "probability_semantics": "uncalibrated independent reference BF16 success; not quantized variants",
            "all": summarize(np.ones(len(records), dtype=bool)),
            "per_dataset": {str(dataset): summarize(records["dataset"].to_numpy() == dataset)
                            for dataset in sorted(set(records["dataset"]))}}


def _evaluate_model(model, loader, criterion, device: str) -> tuple[float, np.ndarray, np.ndarray]:
    import torch

    model.eval()
    losses: list[float] = []
    logits_parts = []
    label_parts = []
    with torch.no_grad():
        for batch in loader:
            embedding, task_type, input_len, output_len, labels = batch[:5]
            embedding = embedding.to(device)
            task_type = task_type.to(device)
            input_len = input_len.to(device)
            output_len = output_len.to(device)
            labels = labels.to(device)
            logits = model(embedding, task_type, input_len, output_len)
            losses.append(float(criterion(logits, labels).item()))
            logits_parts.append(logits.cpu())
            label_parts.append(labels.cpu())
    return (
        float(np.mean(losses)),
        torch.cat(logits_parts).numpy(),
        torch.cat(label_parts).numpy(),
    )


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    required = {
        "seed",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "dropout",
        "early_stopping_patience",
        "embedding_model",
        "model_lock",
        "embedding_batch_size",
        "length_normalization_max",
        "class_weighting",
        "selection_metric",
        "label_smoothing",
        "underestimation_penalty",
        "classifier_type",
        "ordinal_target_smoothing",
        "calibrate_decision_thresholds",
        "threshold_calibration_grid_size",
        "threshold_calibration_passes",
        "threshold_severe_underestimation_penalty",
        "threshold_max_severe_underestimation_rate",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Difficulty config is missing fields: {sorted(missing)}")
    return config


def _resolve_embedding_source(config: Mapping[str, Any]) -> tuple[str, str | None]:
    model_id = str(config["embedding_model"])
    lock_path = Path(str(config["model_lock"]))
    if not lock_path.is_file():
        raise FileNotFoundError(lock_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    record = lock.get("support_models", {}).get("embedding", {})
    if record.get("model_id") != model_id:
        raise ValueError(
            f"Model lock embedding {record.get('model_id')} does not match {model_id}"
        )
    local_path = Path(str(record.get("local_path", "")))
    if not local_path.is_dir():
        raise FileNotFoundError(f"Embedding model directory is unavailable: {local_path}")
    return str(local_path), record.get("revision")


def _load_labels_and_outcomes(
    labels_path: Path, explicit_outcomes: Sequence[str] | None
) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    outcome_paths = resolve_outcome_paths(labels_path, explicit_outcomes)
    labels = pd.read_parquet(labels_path)
    outcomes = pd.concat(
        [pd.read_parquet(path) for path in outcome_paths], ignore_index=True
    )
    return labels, outcomes, outcome_paths


def run_training(args: argparse.Namespace) -> Path:
    import torch
    from sklearn.metrics import confusion_matrix
    from sentence_transformers import SentenceTransformer
    from torch.utils.data import DataLoader, TensorDataset

    from .estimator import (DifficultyClassifierStage1, OrdinalDifficultyClassifier,
                            HierarchicalDifficultyClassifier, MultilabelDifficultyClassifier,
                            MULTILABEL_SCHEMA)

    config = _load_config(Path(args.config))
    if config.get("classifier_type") not in {"softmax", "ordinal", "hierarchical", "multilabel"}:
        raise ValueError("Unknown difficulty classifier_type")
    is_multilabel = config["classifier_type"] == "multilabel"
    if is_multilabel != (config.get("loss_type") == "multi_label_hierarchical"):
        raise ValueError("Multilabel loss requires classifier_type=multilabel and loss_type=multi_label_hierarchical together")
    if is_multilabel and (not math.isfinite(float(config.get("multilabel_loss_weight", 1.0)))
                         or float(config.get("multilabel_loss_weight", 1.0)) <= 0):
        raise ValueError("Multilabel loss weight must be finite and positive")
    allowed_weighting = {"sqrt_inverse_frequency", "inverse_frequency"}
    if is_multilabel:
        allowed_weighting.add("none")
    if config.get("class_weighting") not in allowed_weighting:
        raise ValueError("Unsupported class-weighting strategy")
    if config.get("selection_metric") != "macro_f1":
        raise ValueError("Only macro_f1 checkpoint selection is supported")
    for name in ("epochs", "batch_size"):
        override = getattr(args, name)
        if override is not None:
            config[name] = override
    if args.model_lock is not None:
        config["model_lock"] = args.model_lock
    if args.seed is not None:
        config["seed"] = args.seed
    if int(config["epochs"]) <= 0 or int(config["batch_size"]) <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if not args.train_labels or not args.val_labels:
        raise ValueError("Training requires --train-labels and --val-labels")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    requested_device = args.device
    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested_device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_labels_path = Path(args.train_labels)
    val_labels_path = Path(args.val_labels)
    train_labels, train_outcomes, train_outcome_paths = _load_labels_and_outcomes(
        train_labels_path, args.train_outcomes
    )
    val_labels, val_outcomes, val_outcome_paths = _load_labels_and_outcomes(
        val_labels_path, args.val_outcomes
    )
    if is_multilabel:
        validate_multilabel_targets(train_labels)
        validate_multilabel_targets(val_labels)
    if config["classifier_type"] in {"hierarchical", "multilabel"}:
        _validate_split(train_labels, train_outcomes, "train")
        _validate_split(val_labels, val_outcomes, "validation")
    train_records, output_priors = build_training_records(
        train_labels, train_outcomes, Path(args.data_root)
    )
    val_records, _ = build_training_records(
        val_labels,
        val_outcomes,
        Path(args.data_root),
        output_token_priors=output_priors,
    )
    overlap = set(zip(train_records["dataset"], train_records["request_id"])).intersection(
        zip(val_records["dataset"], val_records["request_id"])
    )
    if overlap:
        raise ValueError(f"Train/validation request leakage detected: {list(overlap)[:5]}")
    if config["classifier_type"] in {"hierarchical", "multilabel"}:
        train_prompts = {" ".join(prompt.split()) for prompt in train_records["prompt"]}
        val_prompts = {" ".join(prompt.split()) for prompt in val_records["prompt"]}
        if train_prompts.intersection(val_prompts):
            raise ValueError("Train/validation prompt leakage detected")

    embedding_source, embedding_revision = _resolve_embedding_source(config)
    print(f"Difficulty device: {device}")
    print(f"Embedding model: {config['embedding_model']} @ {embedding_revision}")
    embedder = SentenceTransformer(embedding_source, device=device)
    train_embeddings = embedder.encode(
        train_records["prompt"].tolist(),
        batch_size=int(config["embedding_batch_size"]),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    val_embeddings = embedder.encode(
        val_records["prompt"].tolist(),
        batch_size=int(config["embedding_batch_size"]),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embedding_dim = int(train_embeddings.shape[1])
    del embedder
    if device == "cuda":
        torch.cuda.empty_cache()

    length_max = float(config["length_normalization_max"])

    _loss_type = str(config.get("loss_type", ""))

    def make_dataset(records: pd.DataFrame, embeddings: np.ndarray) -> TensorDataset:
        base = [
            torch.tensor(embeddings, dtype=torch.float32),
            torch.tensor(records[["task_type_code"]].to_numpy(), dtype=torch.float32),
            torch.tensor(
                np.clip(records[["input_tokens"]].to_numpy() / length_max, 0.0, 1.0),
                dtype=torch.float32,
            ),
            torch.tensor(
                np.clip(
                    records[["predicted_output_tokens"]].to_numpy() / length_max,
                    0.0,
                    1.0,
                ),
                dtype=torch.float32,
            ),
            torch.tensor(records["label_index"].to_numpy(), dtype=torch.long),
        ]
        if _loss_type == "multi_label_hierarchical":
            passed_cols = ["passed_level_0", "passed_level_1", "passed_level_2", "passed_level_3"]
            base.append(
                torch.tensor(records[passed_cols].to_numpy(), dtype=torch.float32)
            )
        return TensorDataset(*base)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        make_dataset(train_records, train_embeddings),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        make_dataset(val_records, val_embeddings),
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    classifier_type = str(config["classifier_type"])
    train_label_values = train_records["label_index"].to_numpy()
    if classifier_type == "hierarchical":
        model = HierarchicalDifficultyClassifier(
            embedding_dim=embedding_dim, hidden_dims=[512, 128],
            dropout=float(config["dropout"]),
        ).to(device)
        level_weights, bot_weights = hierarchical_class_weights(
            train_label_values, train_records["task_type_code"].to_numpy(),
            str(config["class_weighting"]),
        )
        level_weight_tensor = torch.tensor(level_weights, dtype=torch.float32, device=device)
        bot_weight_tensor = torch.tensor(bot_weights, dtype=torch.float32, device=device)
        training_weights = {"task_order": ["gsm8k", "mbpp"],
                            "level_weights": level_weights.tolist(), "bot_weights": bot_weights.tolist()}

        def training_criterion(logits, labels, task_codes):
            return hierarchical_training_loss(
                logits, labels, level_weight_tensor, bot_weight_tensor,
                task_codes=task_codes, label_smoothing=float(config["label_smoothing"]),
            )

        def val_criterion(logits, labels):
            from .estimator import hierarchical_logits_to_class_probabilities
            probabilities = hierarchical_logits_to_class_probabilities(logits)
            return torch.nn.functional.nll_loss(probabilities.clamp_min(1e-12).log(), labels)

    elif classifier_type == "multilabel":
        model = MultilabelDifficultyClassifier(
            embedding_dim=embedding_dim, hidden_dims=[512, 128],
            dropout=float(config["dropout"]),
        ).to(device)
        if config["class_weighting"] == "none":
            level_weights = np.ones((2, 4), dtype=np.float32)
            bot_weights = np.ones((2, 2), dtype=np.float32)
        else:
            level_weights, bot_weights = hierarchical_class_weights(
                train_label_values, train_records["task_type_code"].to_numpy(),
                str(config["class_weighting"]),
            )
        level_weight_tensor = torch.tensor(level_weights, dtype=torch.float32, device=device)
        bot_weight_tensor = torch.tensor(bot_weights, dtype=torch.float32, device=device)
        training_weights = {"task_order": ["gsm8k", "mbpp"],
                            "level_weights": level_weights.tolist(), "bot_weights": bot_weights.tolist()}

        def training_criterion(logits, labels, task_codes, passed_targets):
            return multi_label_hierarchical_loss(
                logits, labels, passed_targets, level_weight_tensor, bot_weight_tensor,
                task_codes=task_codes, label_smoothing=float(config["label_smoothing"]),
                auxiliary_weight=float(config.get("multilabel_loss_weight", 1.0)),
            )

        def val_criterion(logits, labels):
            from .estimator import multilabel_logits_to_class_probabilities
            probabilities = multilabel_logits_to_class_probabilities(logits)
            return torch.nn.functional.nll_loss(probabilities.clamp_min(1e-12).log(), labels)

        training_weights["auxiliary_weighting"] = "unweighted_binary_cross_entropy"
        training_weights["auxiliary_loss_weight"] = float(config.get("multilabel_loss_weight", 1.0))

    elif classifier_type == "ordinal":
        model = OrdinalDifficultyClassifier(
            embedding_dim=embedding_dim,
            hidden_dims=[512, 128],
            num_thresholds=len(LABEL_NAMES) - 1,
            dropout=float(config["dropout"]),
        ).to(device)
        threshold_positive_weights = ordinal_positive_weights(
            train_label_values, len(LABEL_NAMES) - 1
        )
        threshold_weight_tensor = torch.tensor(
            threshold_positive_weights, dtype=torch.float32, device=device
        )
        training_weights = {
            "threshold_positive_weights": threshold_positive_weights.tolist()
        }

        def training_criterion(logits, labels):
            return ordinal_training_loss(
                logits,
                labels,
                threshold_weight_tensor,
                target_smoothing=float(config["ordinal_target_smoothing"]),
            )

        def val_criterion(logits, labels):
            return torch.nn.functional.binary_cross_entropy_with_logits(
                logits, ordinal_targets(labels, logits.shape[1])
            )

    else:
        model = DifficultyClassifierStage1(
            embedding_dim=embedding_dim,
            hidden_dims=[512, 128],
            num_classes=len(LABEL_NAMES),
            dropout=float(config["dropout"]),
        ).to(device)
        weight_function = (
            inverse_frequency_weights
            if config["class_weighting"] == "inverse_frequency"
            else sqrt_inverse_frequency_weights
        )
        class_weights = weight_function(train_label_values, len(LABEL_NAMES))
        class_weight_tensor = torch.tensor(
            class_weights, dtype=torch.float32, device=device
        )
        training_weights = {"class_weights": class_weights.tolist()}

        def training_criterion(logits, labels):
            return difficulty_training_loss(
                logits,
                labels,
                class_weight_tensor,
                underestimation_penalty=float(config["underestimation_penalty"]),
                label_smoothing=float(config["label_smoothing"]),
            )

        val_criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    best_score = -math.inf
    best_epoch = 0
    best_state = None
    patience = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        train_losses: list[float] = []
        for batch in train_loader:
            if _loss_type == "multi_label_hierarchical":
                embedding, task_type, input_len, output_len, labels, passed_targets = batch
            else:
                embedding, task_type, input_len, output_len, labels = batch
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                embedding.to(device),
                task_type.to(device),
                input_len.to(device),
                output_len.to(device),
            )
            if _loss_type == "multi_label_hierarchical":
                loss = training_criterion(logits, labels.to(device), task_type.to(device), passed_targets.to(device))
            elif classifier_type == "hierarchical":
                loss = training_criterion(logits, labels.to(device), task_type.to(device))
            else:
                loss = training_criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        val_loss, val_logits, val_targets = _evaluate_model(
            model, val_loader, val_criterion, device
        )
        val_metrics, _, _ = _classification_metrics(
            val_logits, val_targets, 1.0, classifier_type
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
        }
        history.append(row)
        severe_rate = val_metrics["severe_underestimation_rate"]
        severe_text = "n/a" if severe_rate is None else f"{severe_rate:.4f}"
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_acc={row['val_accuracy']:.4f} "
            f"val_macro_f1={row['val_macro_f1']:.4f} "
            f"severe_under={severe_text}"
        )
        score = float(val_metrics["macro_f1"])
        if score > best_score + float(config.get("min_delta", 1e-4)):
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if patience >= int(config["early_stopping_patience"]):
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    last_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    val_loss, val_logits, val_targets = _evaluate_model(
        model, val_loader, val_criterion, device
    )
    uncalibrated, _, _ = _classification_metrics(
        val_logits, val_targets, 1.0, classifier_type
    )
    calibration_method = "joint_log_probability" if classifier_type in {"hierarchical", "multilabel"} else "head_temperature"
    temperature = fit_temperature(val_logits, val_targets, classifier_type, calibration_method)
    decision_thresholds = np.zeros(len(LABEL_NAMES) - 1, dtype=np.float64)
    if classifier_type == "ordinal" and bool(config["calibrate_decision_thresholds"]):
        decision_thresholds = fit_ordinal_decision_thresholds(
            val_logits,
            val_targets,
            grid_size=int(config["threshold_calibration_grid_size"]),
            passes=int(config["threshold_calibration_passes"]),
            severe_underestimation_penalty=float(
                config["threshold_severe_underestimation_penalty"]
            ),
            max_severe_underestimation_rate=float(
                config["threshold_max_severe_underestimation_rate"]
            ),
        )
    calibrated, probabilities, predictions = _classification_metrics(
        val_logits,
        val_targets,
        temperature,
        classifier_type,
        decision_thresholds,
        calibration_method,
    )
    threshold_constraint_satisfied = None if classifier_type in {"hierarchical", "multilabel"} else True
    if classifier_type == "ordinal" and bool(config["calibrate_decision_thresholds"]):
        maximum_severe_rate = float(
            config["threshold_max_severe_underestimation_rate"]
        )
        threshold_constraint_satisfied = (
            float(calibrated["severe_underestimation_rate"])
            <= maximum_severe_rate + 1e-12
        )
        if not threshold_constraint_satisfied:
            raise RuntimeError(
                "Decision-threshold calibration could not satisfy the configured "
                "severe-underestimation constraint"
            )

    checkpoint_common = {
        "schema_version": "1.0",
        "calibration_method": calibration_method,
        "classifier_type": classifier_type,
        "embedding_dim": embedding_dim,
        "label_names": list(LABEL_NAMES),
        "embedding_model": str(config["embedding_model"]),
        "embedding_revision": embedding_revision,
        "length_normalization_max": int(length_max),
        "output_token_priors": output_priors,
        "temperature": temperature,
        "training_weights": training_weights,
        "config": config,
    }
    if is_multilabel:
        checkpoint_common["multilabel_schema"] = MULTILABEL_SCHEMA
    torch.save(
        {
            **checkpoint_common,
            "model": best_state,
            "epoch": best_epoch,
            "decision_thresholds": decision_thresholds.tolist(),
        },
        output_dir / "best.pt",
    )
    torch.save(
        {
            **checkpoint_common,
            "model": last_state,
            "epoch": len(history),
            "temperature": 1.0,
            "decision_thresholds": [0.0] * (len(LABEL_NAMES) - 1),
        },
        output_dir / "last.pt",
    )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    np.save(output_dir / "validation_logits.npy", val_logits)
    np.save(output_dir / "validation_targets.npy", val_targets)

    prediction_frame = val_records[RECORD_KEY + ["label", "label_index"]].copy()
    prediction_frame["predicted_index"] = predictions
    prediction_frame["predicted_label"] = [LABEL_NAMES[index] for index in predictions]
    prediction_frame["confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(LABEL_NAMES):
        prediction_frame[f"prob_{label}"] = probabilities[:, index]
    auxiliary_metrics = (_multilabel_report(val_records, val_logits, prediction_frame)
                         if is_multilabel else None)
    prediction_frame.to_parquet(output_dir / "predictions.parquet", index=False)

    matrix = confusion_matrix(
        val_targets, predictions, labels=np.arange(len(LABEL_NAMES))
    )
    pd.DataFrame(matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
        output_dir / "confusion_matrix.csv", index_label="true_label"
    )
    metrics = {
        "classifier_type": classifier_type,
        "calibration_method": calibration_method,
        "best_epoch": best_epoch,
        "temperature": temperature,
        "decision_thresholds": decision_thresholds.tolist(),
        "threshold_constraint_satisfied": threshold_constraint_satisfied,
        "validation_loss": val_loss,
        "uncalibrated": uncalibrated,
        "calibrated": calibrated,
        "train_size": int(len(train_records)),
        "validation_size": int(len(val_records)),
        "train_label_counts": {
            label: int((train_records["label"] == label).sum()) for label in LABEL_NAMES
        },
        "validation_label_counts": {
            label: int((val_records["label"] == label).sum()) for label in LABEL_NAMES
        },
    }
    if classifier_type in {"hierarchical", "multilabel"}:
        metrics.update(
            metric_schema="bot_separate_v1",
            ordinary_severe_cap_satisfied=(
                None if calibrated["ordinary_severe_underestimation_rate"] is None
                else calibrated["ordinary_severe_underestimation_rate"]
                <= float(config["threshold_max_severe_underestimation_rate"])
            ),
            per_dataset=_per_dataset_metrics(val_logits, val_targets, val_records["dataset"],
                                             temperature, classifier_type, calibration_method=calibration_method),
        )
        _add_per_task_risk_caps(metrics, config)
    if is_multilabel:
        metrics["multilabel"] = auxiliary_metrics
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    resolved_config = dict(config)
    resolved_config.update(
        device=device,
        train_labels=str(train_labels_path),
        val_labels=str(val_labels_path),
        train_outcomes=[str(path) for path in train_outcome_paths],
        val_outcomes=[str(path) for path in val_outcome_paths],
        output_token_priors=output_priors,
    )
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
    )
    manifest_paths = [
        Path(args.config),
        train_labels_path,
        val_labels_path,
        *train_outcome_paths,
        *val_outcome_paths,
    ]
    if classifier_type in {"hierarchical", "multilabel"}:
        manifest_paths.append(Path(config["model_lock"]))
        for records in (train_records, val_records):
            for dataset, split in records[["dataset", "split"]].drop_duplicates().itertuples(index=False):
                manifest_paths.append(Path(args.data_root) / dataset / f"{split}.jsonl")
    manifest = {
        "schema_version": "1.0",
        "seed": seed,
        "inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in manifest_paths
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved difficulty checkpoint: {output_dir / 'best.pt'}")
    print(f"Best validation Macro-F1: {best_score:.4f} (epoch {best_epoch})")
    print(f"Calibration temperature: {temperature:.4f}")
    return output_dir


def run_evaluation(args: argparse.Namespace) -> Path:
    """Evaluate a frozen Stage-1 checkpoint without fitting or changing anything."""
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import confusion_matrix
    from .estimator import DifficultyEstimator

    if not args.checkpoint or not args.eval_labels:
        raise ValueError("Evaluation requires --checkpoint and --eval-labels")
    checkpoint_path = Path(args.checkpoint)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(state["config"])
    if args.model_lock is not None:
        config["model_lock"] = args.model_lock
    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Evaluation output directory is not empty: {output_dir}")
    labels_path = Path(args.eval_labels)
    labels, outcomes, outcome_paths = _load_labels_and_outcomes(labels_path, args.eval_outcomes)
    if state.get("classifier_type") == "multilabel":
        validate_multilabel_targets(labels)
    splits = set(labels.get("split", []))
    if len(splits) != 1 or not splits.issubset({"validation", "test"}):
        raise ValueError("Frozen evaluation requires one validation or test split")
    _validate_split(labels, outcomes, next(iter(splits)))
    records, _ = build_training_records(labels, outcomes, Path(args.data_root),
                                        output_token_priors=state["output_token_priors"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    source, revision = _resolve_embedding_source(config)
    if revision != state.get("embedding_revision"):
        raise ValueError("Evaluation embedding revision does not match checkpoint")
    embedder = SentenceTransformer(source, device=device)
    estimator = DifficultyEstimator(embedding_model_name=config["embedding_model"],
                                    embedding_model=embedder, classifier_checkpoint=checkpoint_path,
                                    device=device)
    embeddings = embedder.encode(records["prompt"].tolist(), batch_size=int(config["embedding_batch_size"]),
                                 convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    parts = []
    batch_size = int(config["batch_size"])
    length_max = float(estimator.length_normalization_max)
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = records.iloc[start:start + batch_size]
            parts.append(estimator.classifier(
                torch.as_tensor(embeddings[start:start + batch_size], dtype=torch.float32, device=device),
                torch.as_tensor(batch[["task_type_code"]].to_numpy(), dtype=torch.float32, device=device),
                torch.as_tensor(np.clip(batch[["input_tokens"]].to_numpy() / length_max, 0., 1.),
                                dtype=torch.float32, device=device),
                torch.as_tensor(np.clip(batch[["predicted_output_tokens"]].to_numpy() / length_max, 0., 1.),
                                dtype=torch.float32, device=device),
            ).cpu().numpy())
    logits = np.concatenate(parts)
    if getattr(estimator, "bot_logit_offsets", None) is not None:
        from .estimator import correct_hierarchical_bot_logits
        logits = correct_hierarchical_bot_logits(
            torch.as_tensor(logits), records["task_type_code"].to_numpy(),
            estimator.bot_logit_offsets).numpy()
    targets = records["label_index"].to_numpy()
    temperature = float(estimator.calibration_temperature)
    classifier_type = estimator.classifier_type
    thresholds = estimator.decision_thresholds
    metrics, probabilities, predictions = _classification_metrics(
        logits, targets, temperature, classifier_type, thresholds,
        estimator.calibration_method,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = records[RECORD_KEY + ["label", "label_index"]].copy()
    frame["predicted_index"] = predictions
    frame["predicted_label"] = [LABEL_NAMES[index] for index in predictions]
    frame["confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(LABEL_NAMES):
        frame[f"prob_{label}"] = probabilities[:, index]
    auxiliary_metrics = (_multilabel_report(records, logits, frame)
                         if classifier_type == "multilabel" else None)
    frame.to_parquet(output_dir / "predictions.parquet", index=False)
    report = {"mode": "frozen_evaluation", "samples": len(records),
              "bot_logit_offsets": getattr(estimator, "bot_logit_offsets", None),
              "calibration_method": estimator.calibration_method,
              "classifier_type": classifier_type, "temperature": temperature,
              "results": metrics,
              "per_dataset": _per_dataset_metrics(logits, targets, records["dataset"],
                                                   temperature, classifier_type, thresholds, estimator.calibration_method)}
    if classifier_type in {"hierarchical", "multilabel"}:
        _add_per_task_risk_caps(report, config)
    if classifier_type == "multilabel":
        report["multilabel"] = auxiliary_metrics
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for dataset in sorted(set(records["dataset"])):
        mask = records["dataset"].to_numpy() == dataset
        matrix = confusion_matrix(targets[mask], predictions[mask], labels=np.arange(5))
        pd.DataFrame(matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
            output_dir / f"{dataset}_confusion_matrix.csv", index_label="true_label",
        )
    inputs = [checkpoint_path, labels_path, *outcome_paths, Path(config["model_lock"])]
    for dataset in sorted(set(records["dataset"])):
        inputs.append(Path(args.data_root) / dataset / f"{next(iter(splits))}.jsonl")
    (output_dir / "manifest.json").write_text(json.dumps({
        "mode": "frozen_evaluation", "weights_updated": False, "calibration_fitted": False,
        "embedding_revision": revision,
        "inputs": [{"path": str(path), "sha256": _sha256(path)} for path in inputs],
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the request difficulty classifier")
    parser.add_argument("--config", default="configs/difficulty.yaml")
    parser.add_argument("--train-labels")
    parser.add_argument("--val-labels")
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--train-outcomes", nargs="+")
    parser.add_argument("--val-outcomes", nargs="+")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model-lock", help="Override config model-lock location")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--eval-labels")
    parser.add_argument("--eval-outcomes", nargs="+")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.evaluate_only:
        run_evaluation(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
