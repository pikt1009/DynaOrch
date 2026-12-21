"""Train and calibrate the independent Stage-2 probe difficulty classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .estimator import (
    DifficultyEstimator,
    ordinal_logits_to_class_probabilities as stage1_ordinal_probabilities,
    ordinal_logits_to_predictions as stage1_ordinal_predictions,
)
from .probe_model import (
    FEATURE_SCHEMA,
    ProbeOrdinalDifficultyClassifier,
    ProbeCategoricalDifficultyClassifier,
    build_probe_features,
)
from .train import (
    LABEL_NAMES, LABEL_TO_INDEX, _resolve_embedding_source, _load_labels_and_outcomes,
    build_training_records, resolve_outcome_paths,
    fit_ordinal_decision_thresholds, fit_temperature,
    _validate_split,
)
from ..schemas import TaskType


@dataclass(frozen=True)
class CascadeCalibration:
    trigger_threshold: float
    probe_rate: float
    macro_f1: float
    severe_underestimation_rate: float
    predictions: tuple[int, ...]


def _array(values: Sequence[Any], *, dtype: Any) -> np.ndarray:
    result = np.asarray(values, dtype=dtype)
    if result.ndim != 1 or len(result) == 0:
        raise ValueError("cascade calibration inputs must be non-empty vectors")
    return result


def _macro_f1(targets: np.ndarray, predictions: np.ndarray) -> float:
    values: list[float] = []
    for label in range(len(LABEL_NAMES)):
        true_positive = int(((targets == label) & (predictions == label)).sum())
        false_positive = int(((targets != label) & (predictions == label)).sum())
        false_negative = int(((targets == label) & (predictions != label)).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        values.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(values))


def difficulty_guard_metrics(targets, predictions) -> dict[str, Any]:
    """Separate model-level underestimation from failure-pool detection."""
    truth = _array(targets, dtype=np.int64)
    predicted = _array(predictions, dtype=np.int64)
    if truth.shape != predicted.shape:
        raise ValueError("difficulty predictions and targets must have equal length")
    if ((truth < 0) | (truth > 4) | (predicted < 0) | (predicted > 4)).any():
        raise ValueError("difficulty labels must be in [0, 4]")
    ordinary, bot = truth < 4, truth == 4
    return {
        "accuracy": float((truth == predicted).mean()),
        "macro_f1": _macro_f1(truth, predicted),
        "ordinary_count": int(ordinary.sum()),
        "bot_count": int(bot.sum()),
        "ordinary_severe_underestimation_rate": (
            float((predicted[ordinary] <= truth[ordinary] - 2).mean())
            if ordinary.any() else None
        ),
        "ordinary_as_bot_rate": (
            float((predicted[ordinary] == 4).mean()) if ordinary.any() else None
        ),
        "bot_miss_rate": float((predicted[bot] != 4).mean()) if bot.any() else None,
    }


def calibrate_task_triggers(
    *, confidence, stage1_predictions, stage2_predictions, targets, datasets,
    max_probe_rate: float, max_severe_rate: float,
) -> dict[str, dict[str, Any]]:
    """Select validation-only task triggers, allowing an explicit no-probe policy."""
    if not 0.0 <= max_probe_rate <= 1.0 or not 0.0 <= max_severe_rate <= 1.0:
        raise ValueError("cascade rate constraints must lie in [0, 1]")
    confidence = _array(confidence, dtype=np.float64)
    first = _array(stage1_predictions, dtype=np.int64)
    second = _array(stage2_predictions, dtype=np.int64)
    truth = _array(targets, dtype=np.int64)
    datasets = _array(datasets, dtype=str)
    if len({len(confidence), len(first), len(second), len(truth), len(datasets)}) != 1:
        raise ValueError("task calibration inputs must have equal length")
    if (not np.isfinite(confidence).all()
            or ((confidence < 0) | (confidence > 1)).any()):
        raise ValueError("Stage-1 confidence must be finite and in [0, 1]")
    if set(datasets).difference({"gsm8k", "mbpp"}):
        raise ValueError("unsupported task calibration dataset")
    difficulty_guard_metrics(truth, second)
    policies = {}
    for dataset in sorted(set(datasets)):
        mask = datasets == dataset
        t, p1, p2, c = truth[mask], first[mask], second[mask], confidence[mask]
        baseline = difficulty_guard_metrics(t, p1)
        def rank(metrics, rate):
            return (metrics["macro_f1"], metrics["accuracy"],
                    -(metrics["ordinary_severe_underestimation_rate"] or 0.0),
                    -(metrics["ordinary_as_bot_rate"] or 0.0),
                    -(metrics["bot_miss_rate"] or 0.0), -rate)
        best_rank = rank(baseline, 0.0)
        best = {"enabled": False, "trigger_threshold": 0.0, "probe_rate": 0.0,
                "reason": "no_guarded_validation_gain", "stage1": baseline,
                "cascade": dict(baseline)}
        for threshold in np.unique(c):
            use_probe = c <= threshold
            rate = float(use_probe.mean())
            if rate > max_probe_rate + 1e-12:
                continue
            actual = difficulty_guard_metrics(t, np.where(use_probe, p2, p1))
            if any(actual[key] + 1e-12 < baseline[key] for key in ("accuracy", "macro_f1")):
                continue
            error_keys = ("ordinary_severe_underestimation_rate", "ordinary_as_bot_rate", "bot_miss_rate")
            if any(baseline[key] is not None and actual[key] > baseline[key] + 1e-12
                   for key in error_keys):
                continue
            severe = actual["ordinary_severe_underestimation_rate"]
            if severe is not None and severe > max_severe_rate + 1e-12:
                continue
            actual_rank = rank(actual, rate)
            if actual_rank > best_rank:
                best_rank = actual_rank
                best = {"enabled": True, "trigger_threshold": float(threshold),
                        "probe_rate": rate, "reason": "guarded_validation_gain",
                        "stage1": baseline, "cascade": actual}
        severe = best["cascade"]["ordinary_severe_underestimation_rate"]
        best["ordinary_severe_cap_satisfied"] = severe is None or severe <= max_severe_rate + 1e-12
        policies[str(dataset)] = best
    return policies


def calibrate_cascade_trigger(
    stage1_confidence: Sequence[float],
    stage1_predictions: Sequence[int],
    stage2_predictions: Sequence[int],
    targets: Sequence[int],
    *,
    max_probe_rate: float,
    max_severe_rate: float,
) -> CascadeCalibration:
    """Select a validation-only confidence threshold under two hard constraints."""
    if not 0.0 <= max_probe_rate <= 1.0 or not 0.0 <= max_severe_rate <= 1.0:
        raise ValueError("cascade rate constraints must lie in [0, 1]")
    confidence = _array(stage1_confidence, dtype=np.float64)
    first = _array(stage1_predictions, dtype=np.int64)
    second = _array(stage2_predictions, dtype=np.int64)
    truth = _array(targets, dtype=np.int64)
    if len({len(confidence), len(first), len(second), len(truth)}) != 1:
        raise ValueError("cascade calibration inputs must have equal length")
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Stage-1 confidence must be finite and in [0, 1]")
    for name, values in (("stage1", first), ("stage2", second), ("targets", truth)):
        if ((values < 0) | (values >= len(LABEL_NAMES))).any():
            raise ValueError(f"{name} labels must be in [0, 4]")

    candidates = np.concatenate(([-math.inf], np.unique(confidence)))
    feasible: list[tuple[tuple[float, float, float], CascadeCalibration]] = []
    for threshold in candidates:
        use_probe = confidence <= threshold
        probe_rate = float(use_probe.mean())
        if probe_rate > max_probe_rate + 1e-12:
            continue
        predictions = np.where(use_probe, second, first)
        severe = float((predictions <= truth - 2).mean())
        if severe > max_severe_rate + 1e-12:
            continue
        macro_f1 = _macro_f1(truth, predictions)
        result = CascadeCalibration(
            trigger_threshold=float(threshold),
            probe_rate=probe_rate,
            macro_f1=macro_f1,
            severe_underestimation_rate=severe,
            predictions=tuple(int(value) for value in predictions),
        )
        feasible.append(((macro_f1, -probe_rate, -float(threshold)), result))
    if not feasible:
        raise ValueError(
            "No cascade trigger satisfies the probe-rate and severe-underestimation constraints"
        )
    return max(feasible, key=lambda item: item[0])[1]


def _decode_ordinal(logits: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    crossings = logits > np.asarray(thresholds, dtype=np.float64)[None, :]
    return np.cumprod(crossings, axis=1).sum(axis=1).astype(np.int64)


def _positive_weights(targets: torch.Tensor) -> torch.Tensor:
    ordinal = (targets[:, None] > torch.arange(4, device=targets.device)[None, :]).float()
    positive = ordinal.sum(dim=0)
    negative = len(targets) - positive
    if (positive == 0).any() or (negative == 0).any():
        raise ValueError("Stage-2 training needs both sides of every ordinal threshold")
    return negative / positive


def train_stage2_from_tensors(
    *,
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    validation_features: torch.Tensor,
    validation_targets: torch.Tensor,
    validation_stage1_probabilities: torch.Tensor,
    validation_stage1_predictions: torch.Tensor,
    embedding_dim: int,
    output_path: Path,
    stage1_sha256: str,
    probe_protocol_hash: str,
    normalization_metadata: Mapping[str, Any],
    embedding_model_id: str = "unknown",
    hidden_dims: Sequence[int] = (512, 128),
    dropout: float = 0.1,
    epochs: int = 50,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    max_probe_rate: float = 0.40,
    max_severe_rate: float = 0.075,
    seed: int = 2026,
    device: str = "cpu",
    early_stopping_patience: int = 8,
) -> dict[str, Any]:
    """Train from materialized features; used by the CLI and contract tests."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be positive")
    expected_dim = 2 * embedding_dim + 11
    for name, features, targets in (
        ("train", train_features, train_targets),
        ("validation", validation_features, validation_targets),
    ):
        if features.ndim != 2 or features.shape[1] != expected_dim:
            raise ValueError(f"{name} features have an incompatible dimension")
        if targets.ndim != 1 or len(features) != len(targets):
            raise ValueError(f"{name} features and targets are misaligned")
    if validation_stage1_probabilities.shape != (len(validation_targets), 5):
        raise ValueError("validation Stage-1 probabilities must have shape (n, 5)")
    if validation_stage1_predictions.shape != validation_targets.shape:
        raise ValueError("validation Stage-1 predictions are misaligned")

    train_features = train_features.to(device=device, dtype=torch.float32)
    train_targets = train_targets.to(device=device, dtype=torch.long)
    validation_features = validation_features.to(device=device, dtype=torch.float32)
    validation_targets = validation_targets.to(device=device, dtype=torch.long)
    model = ProbeOrdinalDifficultyClassifier(
        embedding_dim=embedding_dim, hidden_dims=hidden_dims, dropout=dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    positive_weights = _positive_weights(train_targets)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = math.inf
    stale_epochs = 0
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_features)
        ordinal_targets = (
            train_targets[:, None] > torch.arange(4, device=device)[None, :]
        ).float()
        loss = F.binary_cross_entropy_with_logits(
            logits, ordinal_targets, pos_weight=positive_weights
        )
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_features)
            validation_ordinal = (
                validation_targets[:, None] > torch.arange(4, device=device)[None, :]
            ).float()
            validation_loss = float(
                F.binary_cross_entropy_with_logits(
                    validation_logits, validation_ordinal, pos_weight=positive_weights
                ).item()
            )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                break
    if best_state is None:
        raise RuntimeError("Stage-2 training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        validation_logits = model(validation_features).cpu().numpy()
    validation_truth = validation_targets.cpu().numpy()
    temperature = fit_temperature(
        validation_logits, validation_truth, classifier_type="ordinal"
    )
    scaled_logits = validation_logits / temperature
    decision_thresholds = fit_ordinal_decision_thresholds(
        scaled_logits,
        validation_truth,
        grid_size=51,
        passes=3,
        severe_underestimation_penalty=0.25,
        max_severe_underestimation_rate=max_severe_rate,
    )
    stage2_predictions = _decode_ordinal(scaled_logits, decision_thresholds)
    stage1_probabilities = validation_stage1_probabilities.cpu().numpy()
    stage1_predictions = validation_stage1_predictions.cpu().numpy()
    stage1_confidence = stage1_probabilities.max(axis=1)
    calibration = calibrate_cascade_trigger(
        stage1_confidence,
        stage1_predictions,
        stage2_predictions,
        validation_truth,
        max_probe_rate=max_probe_rate,
        max_severe_rate=max_severe_rate,
    )
    stage1_macro_f1 = _macro_f1(validation_truth, stage1_predictions)
    if calibration.macro_f1 <= stage1_macro_f1:
        raise ValueError(
            "Stage-2 cascade does not improve validation Macro-F1 over frozen Stage 1"
        )

    checkpoint = {
        "model": best_state,
        "classifier_type": "ordinal_probe",
        "embedding_dim": int(embedding_dim),
        "hidden_dims": [int(value) for value in hidden_dims],
        "dropout": float(dropout),
        "temperature": float(temperature),
        "decision_thresholds": decision_thresholds.tolist(),
        "trigger_threshold": calibration.trigger_threshold,
        "stage1_sha256": stage1_sha256,
        "probe_protocol_hash": probe_protocol_hash,
        "embedding_model_id": embedding_model_id,
        "feature_schema": list(FEATURE_SCHEMA),
        "label_names": list(LABEL_NAMES),
        "normalization_metadata": dict(normalization_metadata),
        "max_probe_rate": float(max_probe_rate),
        "max_severe_underestimation_rate": float(max_severe_rate),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output_path)
    return {
        "stage1_macro_f1": stage1_macro_f1,
        "cascade_macro_f1": calibration.macro_f1,
        "probe_rate": calibration.probe_rate,
        "severe_underestimation_rate": calibration.severe_underestimation_rate,
        "trigger_threshold": calibration.trigger_threshold,
        "temperature": float(temperature),
        "decision_thresholds": decision_thresholds.tolist(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def categorical_probe_loss(logits, targets, tasks, class_weights):
    """Equal task contributions with bounded training-derived class weights."""
    parts = []
    for task in range(2):
        mask = tasks == task
        if mask.any():
            parts.append(F.cross_entropy(logits[mask], targets[mask], weight=class_weights[task]))
    if not parts:
        raise ValueError("Categorical probe loss requires math/code requests")
    return torch.stack(parts).mean()


def train_categorical_stage2_from_tensors(
    *, train_features, train_targets, validation_features, validation_targets,
    validation_stage1_probabilities, validation_stage1_predictions,
    embedding_dim, output_path, stage1_sha256, probe_protocol_hash,
    normalization_metadata, embedding_model_id="unknown", hidden_dims=(128, 32),
    dropout=0.2, epochs=60, batch_size=128, learning_rate=3e-4, weight_decay=1e-3,
    max_probe_rate=0.4, max_severe_rate=0.075, seed=2026, device="cpu",
    early_stopping_patience=10,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if min(epochs, batch_size, early_stopping_patience) <= 0:
        raise ValueError("epochs, batch_size and patience must be positive")
    model = ProbeCategoricalDifficultyClassifier(embedding_dim, hidden_dims, dropout).to(device)
    for name, features, targets in (("train", train_features, train_targets),
                                     ("validation", validation_features, validation_targets)):
        model._task_codes(features)
        if targets.ndim != 1 or len(targets) != len(features) or len(targets) == 0:
            raise ValueError(f"{name} targets and features must be nonempty and aligned")
        if (not torch.isfinite(targets).all() or not (targets == targets.long()).all()
                or ((targets < 0) | (targets > 4)).any()):
            raise ValueError(f"{name} targets must be integer labels in [0, 4]")
    nval = len(validation_targets)
    if validation_stage1_probabilities.shape != (nval, 5):
        raise ValueError("Stage-1 validation probabilities must have shape (n, 5)")
    if (not torch.isfinite(validation_stage1_probabilities).all()
            or ((validation_stage1_probabilities < 0) | (validation_stage1_probabilities > 1)).any()
            or not torch.allclose(validation_stage1_probabilities.sum(1), torch.ones(nval, device=validation_stage1_probabilities.device), atol=1e-5)):
        raise ValueError("Stage-1 validation probabilities must be finite and normalized")
    if validation_stage1_predictions.shape != validation_targets.shape:
        raise ValueError("Stage-1 validation predictions are misaligned")
    train_features = train_features.to(device=device, dtype=torch.float32)
    train_targets = train_targets.to(device=device, dtype=torch.long)
    val_features = validation_features.to(device=device, dtype=torch.float32)
    val_targets = validation_targets.to(device=device, dtype=torch.long)
    train_tasks = train_features[:, -3].long()
    val_tasks = val_features[:, -3].long()
    if set(train_tasks.cpu().tolist()) != {0, 1} or set(val_tasks.cpu().tolist()) != {0, 1}:
        raise ValueError("Categorical probe training requires math and code in both splits")
    model.fit_normalization(train_features)
    weights = torch.ones(2, 5, device=device)
    for task in range(2):
        labels = train_targets[train_tasks == task]
        counts = torch.bincount(labels, minlength=5).float()
        weights[task] = (len(labels) / (5 * counts.clamp_min(1))).sqrt().clamp(max=3.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    history, best_state, best_score, best_epoch, stale = [], None, -math.inf, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_targets), generator=generator).to(device)
        losses = []
        for indices in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = categorical_probe_loss(model(train_features[indices]), train_targets[indices],
                                          train_tasks[indices], weights)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            logits = model(val_features)
            predicted = logits.argmax(1).cpu().numpy()
            validation_loss = float(F.cross_entropy(logits, val_targets).item())
        truth, tasks = val_targets.cpu().numpy(), val_tasks.cpu().numpy()
        task_f1 = [_macro_f1(truth[tasks == k], predicted[tasks == k]) for k in range(2)]
        score = float(np.mean(task_f1))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)),
                            validation_loss=validation_loss, task_mean_macro_f1=score,
                            gsm8k_macro_f1=task_f1[0], mbpp_macro_f1=task_f1[1]))
        print(f"stage2 epoch={epoch} loss={np.mean(losses):.4f} val_loss={validation_loss:.4f} "
              f"task_mean_macro_f1={score:.4f} gsm8k={task_f1[0]:.4f} mbpp={task_f1[1]:.4f}")
        if score > best_score + 1e-4:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        if stale >= early_stopping_patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(val_features).cpu().numpy()
    temperature = fit_temperature(logits, truth, "softmax")
    probabilities = torch.softmax(torch.as_tensor(logits) / temperature, 1).numpy()
    second = probabilities.argmax(1)
    first = validation_stage1_predictions.cpu().numpy()
    confidence = validation_stage1_probabilities.cpu().numpy().max(1)
    datasets = np.where(tasks == 0, "gsm8k", "mbpp")
    policies = calibrate_task_triggers(
        confidence=confidence, stage1_predictions=first, stage2_predictions=second,
        targets=truth, datasets=datasets, max_probe_rate=max_probe_rate, max_severe_rate=max_severe_rate)
    used = np.zeros(len(truth), dtype=bool)
    for name, policy in policies.items():
        if policy["enabled"]:
            used |= (datasets == name) & (confidence <= policy["trigger_threshold"])
    cascade = np.where(used, second, first)
    report = dict(classifier_type="categorical_probe_v1", metric_schema="bot_separate_v1",
                  best_epoch=best_epoch, selection_metric="task_mean_macro_f1", temperature=temperature,
                  stage1_macro_f1=_macro_f1(truth, first), cascade_macro_f1=_macro_f1(truth, cascade),
                  accepted=any(policy["enabled"] for policy in policies.values()),
                  probe_rate=float(used.mean()), task_policies=policies, per_dataset={})
    for name in ["all", "gsm8k", "mbpp"]:
        mask = np.ones(len(truth), dtype=bool) if name == "all" else datasets == name
        report["per_dataset"][name] = dict(samples=int(mask.sum()),
            stage1=difficulty_guard_metrics(truth[mask], first[mask]),
            stage2=difficulty_guard_metrics(truth[mask], second[mask]),
            cascade=difficulty_guard_metrics(truth[mask], cascade[mask]), probe_rate=float(used[mask].mean()))
    report["per_task_ordinary_severe_caps_satisfied"] = all(
        policy["ordinary_severe_cap_satisfied"] for policy in policies.values())
    checkpoint = dict(model=best_state, classifier_type="categorical_probe_v1",
                      feature_normalization="training_standardization_v1", embedding_dim=int(embedding_dim),
                      hidden_dims=list(hidden_dims), dropout=dropout, temperature=temperature,
                      decision_thresholds=[0.] * 4, trigger_threshold=0., stage1_sha256=stage1_sha256,
                      probe_protocol_hash=probe_protocol_hash, embedding_model_id=embedding_model_id,
                      feature_schema=list(FEATURE_SCHEMA), label_names=list(LABEL_NAMES),
                      normalization_metadata=dict(normalization_metadata),
                      cascade_policy_version="task_guard_v1", task_policies=policies,
                      class_weighting="per_task_sqrt_inverse_capped_3", class_weights=weights.cpu().tolist(),
                      loss_task_weighting="equal_task_means", calibration_split="validation",
                      epoch=best_epoch, accepted=report["accepted"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output_path)
    pd.DataFrame(history).to_csv(output_path.parent / "training_history.csv", index=False)
    frame = pd.DataFrame(dict(dataset=datasets, label_index=truth,
                              stage1_prediction=first, stage2_prediction=second,
                              cascade_prediction=cascade, used_probe=used))
    for k, name in enumerate(LABEL_NAMES):
        frame[f"stage2_prob_{name}"] = probabilities[:, k]
    frame.to_parquet(output_path.parent / "validation_predictions.parquet", index=False)
    return report


def _materialize_features(
    labels_path: Path,
    probes_path: Path,
    data_root: Path,
    estimator: DifficultyEstimator,
    output_token_priors: Mapping[str, int],
    max_probe_tokens: int,
    outcome_paths: Sequence[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    labels, outcomes, _ = _load_labels_and_outcomes(labels_path, outcome_paths)
    records, _ = build_training_records(
        labels, outcomes, data_root, output_token_priors=output_token_priors,
    )
    probes = pd.read_parquet(probes_path)
    key = ["dataset", "split", "request_id"]
    if labels.duplicated(key).any() or probes.duplicated(key).any():
        raise ValueError("labels and probes must contain unique request keys")
    protocols = probes["protocol_hash"].astype(str).unique().tolist()
    if len(protocols) != 1:
        raise ValueError("probe artifact must contain one protocol hash")
    # Preserve V6's prompt and median input lengths, not the probe model's token counts.
    probe_columns = [*key, "protocol_hash", "probe_prefix", "output_tokens",
                     "mean_normalized_entropy", "mean_confidence"]
    merged = records.merge(probes[probe_columns], on=key, how="left", validate="one_to_one")
    if merged["probe_prefix"].isna().any():
        raise ValueError("every difficulty label must have a matching probe")
    prompts = merged["prompt"].tolist()
    prefixes = merged["probe_prefix"].astype(str).tolist()
    prompt_embeddings = estimator.embedding_model.encode(
        prompts, convert_to_tensor=True, batch_size=64, show_progress_bar=True
    ).to(estimator.device)
    prompt_embeddings = F.normalize(prompt_embeddings, p=2, dim=-1)
    prefix_embeddings = estimator.embedding_model.encode(
        prefixes, convert_to_tensor=True, batch_size=64, show_progress_bar=True
    ).to(estimator.device)
    task_codes = torch.tensor(
        [[0.0 if dataset == "gsm8k" else 1.0] for dataset in merged["dataset"]],
        device=estimator.device,
    )
    input_lengths = torch.tensor(
        [[estimator.normalize_length(int(value))] for value in merged["input_tokens"]],
        device=estimator.device,
    )
    output_lengths = torch.tensor(
        [
            [estimator.normalize_length(int(output_token_priors[str(dataset)]))]
            for dataset in merged["dataset"]
        ],
        device=estimator.device,
    )
    with torch.no_grad():
        stage1_logits = estimator.classifier(
            prompt_embeddings, task_codes, input_lengths, output_lengths
        ) / estimator.calibration_temperature
        if estimator.classifier_type == "ordinal":
            stage1_probabilities = stage1_ordinal_probabilities(stage1_logits)
            thresholds = torch.tensor(
                estimator.decision_thresholds,
                device=stage1_logits.device,
                dtype=stage1_logits.dtype,
            ) / estimator.calibration_temperature
            stage1_predictions = stage1_ordinal_predictions(stage1_logits, thresholds)
        else:
            stage1_probabilities = estimator.class_probabilities(stage1_logits, task_codes)
            stage1_predictions = stage1_probabilities.argmax(dim=1)
    statistics = {
        "mean_normalized_entropy": torch.tensor(
            merged[["mean_normalized_entropy"]].to_numpy(), device=estimator.device, dtype=torch.float32
        ),
        "mean_confidence": torch.tensor(
            merged[["mean_confidence"]].to_numpy(), device=estimator.device, dtype=torch.float32
        ),
        "token_ratio": torch.tensor(
            (merged[["output_tokens"]].to_numpy() / max_probe_tokens).clip(0.0, 1.0),
            device=estimator.device,
            dtype=torch.float32,
        ),
    }
    features = build_probe_features(
        prompt_embeddings,
        stage1_probabilities,
        prefix_embeddings,
        statistics,
        task_codes,
        input_lengths,
        output_lengths,
    )
    targets = torch.tensor(
        [LABEL_TO_INDEX[str(label)] for label in merged["label"]],
        device=estimator.device,
    )
    return (
        features.cpu(), targets.cpu(), stage1_probabilities.cpu(),
        stage1_predictions.cpu(), protocols[0],
    )


def _materialize_features_cached(
    *, labels_path, probes_path, data_root, estimator, output_token_priors,
    max_probe_tokens, outcome_paths=None, feature_cache_dir=None, stage1_checkpoint=None,
):
    if feature_cache_dir is None:
        return _materialize_features(labels_path, probes_path, data_root, estimator,
                                     output_token_priors, max_probe_tokens, outcome_paths)
    if stage1_checkpoint is None:
        raise ValueError("Feature caching requires the frozen Stage-1 checkpoint")
    labels = pd.read_parquet(labels_path)
    sources = [Path(labels_path), Path(probes_path), Path(stage1_checkpoint),
               *resolve_outcome_paths(Path(labels_path), outcome_paths)]
    for dataset, split in labels[["dataset", "split"]].drop_duplicates().itertuples(index=False):
        sources.append(Path(data_root) / str(dataset) / f"{split}.jsonl")
    signature = dict(schema="probe_features_v1", inputs=[_sha256(path) for path in sources],
                     feature_schema=list(FEATURE_SCHEMA), output_token_priors=dict(output_token_priors),
                     length_max=estimator.length_normalization_max, max_probe_tokens=max_probe_tokens)
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache_path = Path(feature_cache_dir) / f"{key}.pt"
    if cache_path.is_file():
        state = torch.load(cache_path, map_location="cpu", weights_only=True)
        if state.get("signature") != signature:
            raise ValueError("Stage-2 feature cache signature mismatch")
        print(f"Stage-2 feature cache hit: {cache_path}")
        return tuple(state["values"])
    result = _materialize_features(labels_path, probes_path, data_root, estimator,
                                   output_token_priors, max_probe_tokens, outcome_paths)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    torch.save(dict(signature=signature, values=list(result)), temporary)
    temporary.replace(cache_path)
    print(f"Stage-2 feature cache saved: {cache_path}")
    return result


def _validate_categorical_inputs(args):
    labels_by_split = {}
    for phase in ("train", "validation"):
        prefix = "train" if phase == "train" else "val"
        labels_path = Path(getattr(args, f"{prefix}_labels"))
        labels, outcomes, _ = _load_labels_and_outcomes(labels_path, getattr(args, f"{prefix}_outcomes", None))
        _validate_split(labels, outcomes, phase)
        keys = ["dataset", "split", "request_id"]
        probes = pd.read_parquet(getattr(args, f"{prefix}_probes"))
        if not set(keys).issubset(probes.columns):
            raise ValueError(f"{phase} probe keys are missing")
        if (labels.duplicated(keys).any() or probes.duplicated(keys).any()
                or set(map(tuple, labels[keys].astype(str).to_numpy())) !=
                   set(map(tuple, probes[keys].astype(str).to_numpy()))):
            raise ValueError(f"{phase} label/probe request keys must match exactly")
        if set(labels["dataset"]).difference({"gsm8k", "mbpp"}):
            raise ValueError("Unsupported Stage-2 dataset")
        required = ["probe_prefix", "protocol_hash", "output_tokens", "mean_normalized_entropy",
                    "mean_confidence", "probe_latency_ms"]
        if not set(required).issubset(probes.columns) or probes[required].isna().any().any():
            raise ValueError(f"{phase} probes have missing features")
        statistics = probes[["output_tokens", "mean_normalized_entropy", "mean_confidence", "probe_latency_ms"]].to_numpy(dtype=float)
        if not np.isfinite(statistics).all() or (statistics < 0).any():
            raise ValueError(f"{phase} probe statistics must be finite and non-negative")
        if (statistics[:, 1:3] > 1).any():
            raise ValueError(f"{phase} entropy/confidence must be in [0, 1]")
        labels_by_split[phase] = labels
    first, second = labels_by_split.values()
    if set(zip(first.dataset, first.request_id)).intersection(zip(second.dataset, second.request_id)):
        raise ValueError("Stage-2 train/validation request leakage")


def _audit_stage1(
    targets: torch.Tensor, predictions: torch.Tensor, metrics_path: Path,
) -> dict[str, Any]:
    reference = json.loads(metrics_path.read_text(encoding="utf-8"))
    truth = targets.cpu().numpy()
    predicted = predictions.cpu().numpy()
    if len(truth) == 0 or predicted.shape != truth.shape:
        raise ValueError("baseline audit requires nonempty aligned predictions")
    actual = {
        "macro_f1": _macro_f1(truth, predicted),
        "accuracy": float((truth == predicted).mean()),
        "severe_underestimation_rate": float((predicted <= truth - 2).mean()),
    }
    expected = reference["calibrated"]
    if expected.get("metric_schema") == "bot_separate_v1":
        ordinary = truth < 4
        actual["severe_underestimation_rate"] = (
            float((predicted[ordinary] <= truth[ordinary] - 2).mean())
            if ordinary.any() else None
        )
    if actual["severe_underestimation_rate"] is None:
        if expected.get("severe_underestimation_rate") is not None:
            raise ValueError("Frozen Stage-1 baseline mismatch: no ordinary requests")
        actual.pop("severe_underestimation_rate")
    differences = {key: actual[key] - float(expected[key]) for key in actual}
    matches = all(abs(value) <= 1e-8 for value in differences.values())
    matches = matches and len(truth) == int(reference["validation_size"])
    report = {
        "baseline_matches_reference": bool(matches),
        "validation_size": len(truth),
        "stage1": actual,
        "reference": {key: expected[key] for key in actual},
        "differences": differences,
        "reference_metrics_path": str(metrics_path),
    }
    if not matches:
        raise ValueError("Frozen Stage-1 baseline mismatch; stop before training: " + json.dumps(report))
    return report


def _load_stage1_estimator(
    checkpoint_path: Path, model_lock: Path, device: str,
) -> DifficultyEstimator:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_id = checkpoint.get("embedding_model")
    if not model_id:
        raise ValueError("Stage-1 checkpoint is missing its embedding_model metadata")
    source, revision = _resolve_embedding_source({
        "embedding_model": model_id, "model_lock": str(model_lock),
    })
    expected_revision = checkpoint.get("embedding_revision")
    if expected_revision and revision != expected_revision:
        raise ValueError("Model lock embedding revision does not match Stage-1 training")
    from sentence_transformers import SentenceTransformer

    print(f"Stage-2 embedding (offline): {source} @ {revision}")
    embedder = SentenceTransformer(source, device=device, local_files_only=True)
    estimator = DifficultyEstimator(
        embedding_model_name=str(model_id),
        embedding_model=embedder,
        classifier_checkpoint=checkpoint_path,
        device=device,
        mode="experimental",
    )
    estimator.classifier.eval()
    return estimator


def run_frozen(args: argparse.Namespace) -> dict[str, Any]:
    """Recalibrate a saved trigger on validation, or evaluate without fitting anything."""
    calibrating = bool(getattr(args, "calibrate_only", False))
    phase = "validation" if calibrating else "test"
    label_arg = getattr(args, "val_labels" if calibrating else "eval_labels", None)
    probe_arg = getattr(args, "val_probes" if calibrating else "eval_probes", None)
    if not label_arg or not probe_arg:
        raise ValueError(f"{phase} labels and probes are required")
    labels_path, probes_path = Path(label_arg), Path(probe_arg)
    labels = pd.read_parquet(labels_path)
    keys = ["dataset", "split", "request_id"]
    if labels.empty or "split" not in labels or set(labels["split"].astype(str)) != {phase}:
        raise ValueError(f"Frozen {phase} mode requires only {phase} labels; no split mixing")
    if labels.duplicated(keys).any() or set(labels["dataset"]).difference({"gsm8k", "mbpp"}):
        raise ValueError("labels contain duplicate or unsupported task keys")
    probes = pd.read_parquet(probes_path)
    if probes.duplicated(keys).any() or set(map(tuple, labels[keys].astype(str).to_numpy())) != set(
        map(tuple, probes[keys].astype(str).to_numpy())
    ):
        raise ValueError("probe and label keys must match exactly")
    second = getattr(args, "stage2_checkpoint", None)
    if not second:
        raise ValueError("--stage2-checkpoint is required in frozen modes")
    second, first = Path(second), Path(args.stage1_checkpoint)
    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty; use a new --out-dir: {output_dir}")
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    lock = Path(getattr(args, "model_lock", None) or config.get("model_lock", "models/model_lock.json"))
    explicit = getattr(args, "val_outcomes" if calibrating else "eval_outcomes", None)
    outcome_paths = resolve_outcome_paths(labels_path, explicit)
    # Use the same frozen local embedder and feature construction as the V6 audit.
    base = _load_stage1_estimator(first, lock, args.device)
    estimator = DifficultyEstimator(
        embedding_model_name=base.embedding_model_name, embedding_model=base.embedding_model,
        classifier_checkpoint=first, stage2_checkpoint=second, device=args.device,
    )
    features, targets, probabilities, stage1_predictions, protocol = _materialize_features_cached(
        labels_path=labels_path, probes_path=probes_path, data_root=Path(args.data_root), estimator=estimator,
        output_token_priors=estimator.output_token_priors, max_probe_tokens=estimator.max_probe_tokens,
        outcome_paths=[str(p) for p in outcome_paths],
        feature_cache_dir=getattr(args, "feature_cache_dir", None), stage1_checkpoint=first,
    )
    if protocol != estimator.stage2_probe_protocol_hash:
        raise ValueError("Probe protocol does not match frozen Stage-2 checkpoint")
    truth, first_predictions = targets.numpy(), stage1_predictions.numpy()
    if not np.array_equal(truth, labels["label"].map(LABEL_TO_INDEX).to_numpy()):
        raise ValueError("materialized features changed request order")
    with torch.inference_mode():
        logits = estimator.stage2_classifier(features.to(args.device)).cpu().numpy()
    if estimator.stage2_classifier_type == "categorical_probe_v1":
        second_predictions = estimator.stage2_probabilities(torch.as_tensor(logits)).argmax(1).numpy()
    else:
        second_predictions = _decode_ordinal(
            logits / estimator.stage2_temperature, estimator.stage2_decision_thresholds,
        )
    confidence = probabilities.numpy().max(axis=1)
    datasets = labels["dataset"].astype(str).to_numpy()
    audit = None
    if calibrating:
        metrics_path = Path(getattr(args, "stage1_metrics", None) or first.parent / "metrics.json")
        audit = _audit_stage1(targets, stage1_predictions, metrics_path)
        policies = calibrate_task_triggers(
            confidence=confidence, stage1_predictions=first_predictions,
            stage2_predictions=second_predictions, targets=truth, datasets=datasets,
            max_probe_rate=float(config.get("max_probe_rate", 0.4)),
            max_severe_rate=float(config.get("max_severe_underestimation_rate", 0.075)),
        )
    else:
        policies = {name: estimator.probe_policy(task) for name, task in (
            ("gsm8k", TaskType.MATH), ("mbpp", TaskType.CODE),
        )}
    used = np.zeros(len(labels), dtype=bool)
    for dataset in sorted(set(datasets)):
        policy = policies.get(dataset, {"enabled": False})
        if policy["enabled"]:
            used |= (datasets == dataset) & (confidence <= policy["trigger_threshold"])
    predictions = np.where(used, second_predictions, first_predictions)
    latencies = labels[keys].merge(
        probes[keys + ["probe_latency_ms"]], on=keys, how="left", validate="one_to_one",
    )["probe_latency_ms"].to_numpy(dtype=float)
    if not np.isfinite(latencies).all() or (latencies < 0).any():
        raise ValueError("probe latency must be finite and non-negative")
    report = {"mode": "validation_recalibration" if calibrating else "frozen_test_evaluation",
              "metric_schema": "bot_separate_v1", "samples": len(labels), "results": {}}
    for dataset in ["all", *sorted(set(datasets))]:
        mask = np.ones(len(labels), dtype=bool) if dataset == "all" else datasets == dataset
        report["results"][dataset] = {
            "samples": int(mask.sum()), "stage1": difficulty_guard_metrics(truth[mask], first_predictions[mask]),
            "cascade": difficulty_guard_metrics(truth[mask], predictions[mask]),
            "probe_count": int(used[mask].sum()), "probe_rate": float(used[mask].mean()),
            "mean_cached_probe_compute_overhead_ms": float((used[mask] * latencies[mask]).mean()),
        }
    report["task_policies"] = policies
    input_paths = [config_path, first, second, lock, labels_path, probes_path, *outcome_paths]
    if calibrating:
        input_paths.append(metrics_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if calibrating:
        checkpoint = torch.load(second, map_location="cpu", weights_only=False)
        checkpoint.update({"cascade_policy_version": "task_guard_v1", "task_policies": policies,
                           "trigger_threshold": 0.0, "calibration_split": "validation",
                           "recalibrated_from_sha256": _sha256(second)})
        if checkpoint.get("classifier_type") == "categorical_probe_v1":
            checkpoint["accepted"] = any(policy["enabled"] for policy in policies.values())
        temporary = output_dir / "best.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output_dir / "best.pt")
        (output_dir / "stage1_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    labels.assign(stage1_prediction=first_predictions, cascade_prediction=predictions,
                  used_probe=used).to_csv(output_dir / "predictions.csv", index=False)
    for dataset in sorted(set(datasets)):
        mask = datasets == dataset
        for name, pred in (("stage1", first_predictions), ("cascade", predictions)):
            matrix = pd.crosstab(pd.Series(truth[mask]), pd.Series(pred[mask])).reindex(
                index=range(5), columns=range(5), fill_value=0,
            )
            matrix.index, matrix.columns = LABEL_NAMES, LABEL_NAMES
            matrix.to_csv(output_dir / f"{dataset}_{name}_confusion.csv")
    (output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = {"mode": report["mode"], "weights_updated": False, "inputs": [
        {"path": str(path), "sha256": _sha256(path)} for path in dict.fromkeys(input_paths)
    ], "outputs": [
        {"path": str(path), "sha256": _sha256(path)}
        for path in sorted(output_dir.iterdir()) if path.is_file()
    ]}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "calibrate_only", False) or getattr(args, "evaluate_only", False):
        return run_frozen(args)
    if not all(getattr(args, name, None) for name in (
        "train_labels", "val_labels", "train_probes", "val_probes",
    )):
        raise ValueError("training/audit requires train and validation labels and probes")
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config["model_lock"] = getattr(args, "model_lock", None) or config.get(
        "model_lock", "models/model_lock.json"
    )
    classifier_type = config.get("classifier_type", "ordinal_probe")
    if classifier_type not in {"ordinal_probe", "categorical_probe_v1"}:
        raise ValueError("Unknown Stage-2 classifier type in config")
    stage1 = Path(args.stage1_checkpoint)
    input_paths = [
        config_path,
        stage1,
        Path(args.train_labels),
        Path(args.val_labels),
        Path(args.train_probes),
        Path(args.val_probes),
        Path(config["model_lock"]),
    ]
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing Stage-2 training inputs: {missing}")
    if classifier_type == "categorical_probe_v1":
        _validate_categorical_inputs(args)
        if args.device == "cpu" and "cpu_threads" in config:
            if int(config["cpu_threads"]) <= 0:
                raise ValueError("cpu_threads must be positive")
            torch.set_num_threads(int(config["cpu_threads"]))
    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty; use a new --out-dir: {output_dir}")
    estimator = _load_stage1_estimator(
        stage1, Path(config["model_lock"]), args.device,
    )
    priors = estimator.output_token_priors
    if not priors:
        raise ValueError("Frozen V6 checkpoint must contain output_token_priors")
    if config.get("output_token_priors", priors) != priors:
        raise ValueError("Remove Stage-2 output_token_priors overrides; use the frozen V6 checkpoint")
    config["output_token_priors"] = dict(priors)
    maximum_tokens = int(config.get("max_probe_tokens", 20))
    validation = _materialize_features_cached(
        labels_path=Path(args.val_labels), probes_path=Path(args.val_probes), data_root=Path(args.data_root),
        estimator=estimator, output_token_priors=priors, max_probe_tokens=maximum_tokens,
        outcome_paths=getattr(args, "val_outcomes", None),
        feature_cache_dir=getattr(args, "feature_cache_dir", None), stage1_checkpoint=stage1,
    )
    metrics_path = Path(getattr(args, "stage1_metrics", None) or stage1.parent / "metrics.json")
    audit = _audit_stage1(validation[1], validation[3], metrics_path)
    audit.update({
        "stage1_sha256": _sha256(stage1),
        "output_token_priors": dict(priors),
        "prompt_embedding_normalized": True,
        "input_length_source": "original_outcome_request_median",
    })
    probe_latencies = pd.read_parquet(args.val_probes)["probe_latency_ms"]
    if not np.isfinite(probe_latencies.to_numpy()).all() or (probe_latencies < 0).any():
        raise ValueError("Probe latencies must be finite and non-negative")
    audit["validation_probe_latency_ms"] = {
        "mean": float(probe_latencies.mean()), "p95": float(probe_latencies.quantile(0.95)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage1_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8",
    )
    if getattr(args, "audit_only", False):
        return audit
    train = _materialize_features_cached(
        labels_path=Path(args.train_labels), probes_path=Path(args.train_probes), data_root=Path(args.data_root),
        estimator=estimator, output_token_priors=priors, max_probe_tokens=maximum_tokens,
        outcome_paths=getattr(args, "train_outcomes", None),
        feature_cache_dir=getattr(args, "feature_cache_dir", None), stage1_checkpoint=stage1,
    )
    if train[4] != validation[4]:
        raise ValueError("train and validation probe protocols do not match")
    trainer = (train_categorical_stage2_from_tensors if classifier_type == "categorical_probe_v1"
               else train_stage2_from_tensors)
    categorical_options = ({"batch_size": int(config.get("batch_size", 128))}
                           if classifier_type == "categorical_probe_v1" else {})
    metrics = trainer(
        train_features=train[0], train_targets=train[1],
        validation_features=validation[0], validation_targets=validation[1],
        validation_stage1_probabilities=validation[2],
        validation_stage1_predictions=validation[3],
        embedding_dim=estimator.embedding_model.get_sentence_embedding_dimension(),
        output_path=output_dir / "best.pt",
        stage1_sha256=_sha256(stage1),
        probe_protocol_hash=train[4],
        normalization_metadata={
            "length_normalization_max": estimator.length_normalization_max,
            "output_token_priors": dict(priors),
            "max_probe_tokens": maximum_tokens,
            "prompt_embedding_normalized": True,
            "input_length_source": "original_outcome_request_median",
        },
        embedding_model_id=estimator.embedding_model_name,
        hidden_dims=config.get("hidden_dims", [512, 128]),
        dropout=float(config.get("dropout", 0.1)),
        epochs=int(config.get("epochs", 50)),
        learning_rate=float(config.get("learning_rate", 3e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
        max_probe_rate=float(config.get("max_probe_rate", 0.40)),
        max_severe_rate=float(config.get("max_severe_underestimation_rate", 0.075)),
        seed=int(config.get("seed", 2026)),
        device=args.device,
        early_stopping_patience=int(config.get("early_stopping_patience", 8)),
        **categorical_options,
    )
    if classifier_type == "categorical_probe_v1":
        frame = pd.read_parquet(output_dir / "validation_predictions.parquet")
        labels = pd.read_parquet(args.val_labels)
        for key in ("request_id", "split", "label"):
            frame[key] = labels[key].to_numpy()
        frame.to_parquet(output_dir / "validation_predictions.parquet", index=False)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
    )
    manifest = {
        "schema_version": "1.0",
        "inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in input_paths
        ],
        "outputs": [
            {"path": str(output_dir / "best.pt"), "sha256": _sha256(output_dir / "best.pt")},
            {"path": str(output_dir / "metrics.json"), "sha256": _sha256(output_dir / "metrics.json")},
        ],
    }
    source_paths = [metrics_path]
    for labels_path, explicit in (
        (Path(args.train_labels), getattr(args, "train_outcomes", None)),
        (Path(args.val_labels), getattr(args, "val_outcomes", None)),
    ):
        source_paths.extend(resolve_outcome_paths(labels_path, explicit))
        if not explicit:
            source_paths.append(labels_path.with_suffix(".summary.json"))
        if classifier_type == "categorical_probe_v1":
            labels = pd.read_parquet(labels_path)
            for dataset, split in labels[["dataset", "split"]].drop_duplicates().itertuples(index=False):
                source_paths.append(Path(args.data_root) / dataset / f"{split}.jsonl")
    manifest["inputs"].extend(
        {"path": str(path), "sha256": _sha256(path)} for path in dict.fromkeys(source_paths)
    )
    manifest["outputs"].append({
        "path": str(output_dir / "stage1_audit.json"),
        "sha256": _sha256(output_dir / "stage1_audit.json"),
    })
    if classifier_type == "categorical_probe_v1":
        for name in ("training_history.csv", "validation_predictions.parquet", "resolved_config.yaml"):
            path = output_dir / name
            manifest["outputs"].append({"path": str(path), "sha256": _sha256(path)})
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Stage-2 probe difficulty model")
    parser.add_argument("--config", default="configs/difficulty_probe.yaml")
    parser.add_argument("--stage1-checkpoint", required=True)
    parser.add_argument("--model-lock", help="Override the config's local model lock path")
    parser.add_argument("--stage1-metrics", help="Frozen V6 metrics (default: beside its checkpoint)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit-only", action="store_true", help="Check frozen V6 features; do not train")
    modes.add_argument("--calibrate-only", action="store_true", help="Guard saved task triggers using validation only")
    modes.add_argument("--evaluate-only", action="store_true", help="Evaluate frozen policies on test; never fit")
    parser.add_argument("--stage2-checkpoint")
    parser.add_argument("--train-labels")
    parser.add_argument("--val-labels")
    parser.add_argument("--train-probes")
    parser.add_argument("--val-probes")
    parser.add_argument("--eval-labels")
    parser.add_argument("--eval-probes")
    parser.add_argument("--eval-outcomes", nargs="+")
    parser.add_argument("--train-outcomes", nargs="+")
    parser.add_argument("--val-outcomes", nargs="+")
    parser.add_argument("--feature-cache-dir", help="Reuse hashed CPU features without re-encoding prompts")
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out-dir", required=True)
    return parser


def main() -> None:
    metrics = run(build_parser().parse_args())
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
