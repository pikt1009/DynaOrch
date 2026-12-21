import hashlib
from pathlib import Path

import pytest
import torch

from wmsched_llm.difficulty.estimator import DifficultyEstimator
from wmsched_llm.difficulty.estimator import DifficultyClassifierStage1
from wmsched_llm.difficulty.probe_model import (
    FEATURE_SCHEMA,
    ProbeOrdinalDifficultyClassifier,
)
from wmsched_llm.difficulty.probe_data import ProbeProtocol
from wmsched_llm.schemas import TaskType


class Embedder:
    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, text, convert_to_tensor=True):
        return torch.tensor([1.0, 0.0, 0.5, 0.25])


class Probe:
    model_id = "probe-model"
    revision = "rev"

    def __init__(self):
        self.calls = 0

    def probe(self, *args, **kwargs):
        self.calls += 1
        return {
            "response": "probe",
            "input_tokens": 4,
            "output_tokens": 10,
            "inference_latency_ms": 12.5,
            "mean_normalized_entropy": 0.8,
            "mean_confidence": 0.2,
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoints(tmp_path: Path, *, mismatch=False):
    stage1_model = DifficultyClassifierStage1(embedding_dim=4)
    stage1 = tmp_path / "stage1.pt"
    torch.save(
        {
            "model": stage1_model.state_dict(),
            "classifier_type": "softmax",
            "temperature": 1.0,
            "label_names": ["level_0", "level_1", "level_2", "level_3", "bot"],
        },
        stage1,
    )
    stage2_model = ProbeOrdinalDifficultyClassifier(
        embedding_dim=4, hidden_dims=[8], dropout=0.0
    )
    stage2 = tmp_path / "stage2.pt"
    torch.save(
        {
            "model": stage2_model.state_dict(),
            "embedding_dim": 4,
            "hidden_dims": [8],
            "dropout": 0.0,
            "temperature": 1.0,
            "decision_thresholds": [0.0, 0.0, 0.0, 0.0],
            "trigger_threshold": 1.0,
            "stage1_sha256": "0" * 64 if mismatch else _sha256(stage1),
            "probe_protocol_hash": ProbeProtocol(
                model_id="probe-model", revision="rev", max_new_tokens=20
            ).protocol_hash(),
            "feature_schema": list(FEATURE_SCHEMA),
            "label_names": ["level_0", "level_1", "level_2", "level_3", "bot"],
            "normalization_metadata": {
                "length_normalization_max": 2048,
                "max_probe_tokens": 20,
                "prompt_embedding_normalized": True,
            },
        },
        stage2,
    )
    return stage1, stage2


def test_experimental_mode_requires_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        DifficultyEstimator(
            embedding_model=Embedder(),
            classifier_checkpoint=tmp_path / "missing.pt",
            mode="experimental",
            device="cpu",
        )


def test_frozen_stage1_is_eval_normalized_and_uses_checkpoint_priors(tmp_path):
    model = DifficultyClassifierStage1(embedding_dim=4)
    checkpoint = tmp_path / "frozen.pt"
    torch.save({
        "model": model.state_dict(), "output_token_priors": {"gsm8k": 73},
    }, checkpoint)
    estimator = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=checkpoint, device="cpu",
    )
    assert not estimator.classifier.training
    first = estimator._stage1_details("question", TaskType.MATH, 20, 999)
    second = estimator._stage1_details("question", TaskType.MATH, 20, 73)
    assert first["embedding"].norm().item() == pytest.approx(1.0)
    assert torch.equal(first["probability_tensor"], second["probability_tensor"])


def test_stage2_rejects_old_unaligned_checkpoint(tmp_path):
    stage1, stage2 = _checkpoints(tmp_path)
    state = torch.load(stage2, map_location="cpu", weights_only=False)
    state["normalization_metadata"].pop("prompt_embedding_normalized")
    torch.save(state, stage2)
    with pytest.raises(ValueError, match="predates aligned V6"):
        DifficultyEstimator(
            embedding_model=Embedder(), classifier_checkpoint=stage1,
            stage2_checkpoint=stage2, device="cpu",
        )


def test_probe_requires_uncertainty_residency_and_budget():
    estimator = DifficultyEstimator(embedding_model=Embedder(), mode="training", device="cpu")
    assert estimator.should_probe(0.2, True, True)
    assert not estimator.should_probe(0.2, False, True)
    assert not estimator.should_probe(0.2, True, False)


def test_stage2_is_not_run_without_all_conditions():
    estimator = DifficultyEstimator(embedding_model=Embedder(), mode="training", device="cpu")
    probe = Probe()
    estimator.estimate(
        "question", TaskType.MATH, 5, 5, probe_backend=probe,
        enable_stage2=True, has_small_model_resident=False, time_budget_allows=True,
    )
    assert probe.calls == 0


def test_stage2_uses_independent_probe_model_and_reports_diagnostics(tmp_path):
    stage1, stage2 = _checkpoints(tmp_path)
    estimator = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=stage1,
        stage2_checkpoint=stage2, device="cpu",
    )
    probe = Probe()
    result = estimator.estimate(
        "question", TaskType.MATH, 5, 5,
        probe_backend=probe, enable_stage2=True,
        has_small_model_resident=True, time_budget_allows=True,
    )

    assert probe.calls == 1
    assert result["used_stage2"] is True
    assert result["probe_reason"] == "stage2_used"
    assert result["probe_latency_ms"] == pytest.approx(12.5)
    assert result["stage1_predicted_level"] in result["probabilities"]
    assert result["probe_statistics"]["output_tokens"] == 10


def test_stage2_rejects_checkpoint_for_different_stage1(tmp_path):
    stage1, stage2 = _checkpoints(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="Stage-1 checkpoint hash"):
        DifficultyEstimator(
            embedding_model=Embedder(), classifier_checkpoint=stage1,
            stage2_checkpoint=stage2, device="cpu",
        )


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"enable_stage2": False, "has_small_model_resident": True,
          "time_budget_allows": True}, "stage2_disabled"),
        ({"enable_stage2": True, "has_small_model_resident": False,
          "time_budget_allows": True}, "probe_not_resident"),
        ({"enable_stage2": True, "has_small_model_resident": True,
          "time_budget_allows": False}, "probe_budget_insufficient"),
    ],
)
def test_stage2_skip_reasons_preserve_stage1(tmp_path, kwargs, reason):
    stage1, stage2 = _checkpoints(tmp_path)
    estimator = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=stage1,
        stage2_checkpoint=stage2, device="cpu",
    )
    result = estimator.estimate(
        "question", TaskType.MATH, 5, 5, probe_backend=Probe(), **kwargs
    )
    assert result["used_stage2"] is False
    assert result["probe_reason"] == reason
    assert result["predicted_level"] == result["stage1_predicted_level"]


def test_probe_failure_falls_back_or_raises_in_strict_mode(tmp_path):
    class BrokenProbe:
        model_id = "probe-model"
        revision = "rev"

        def probe(self, *args, **kwargs):
            raise RuntimeError("probe unavailable")

    stage1, stage2 = _checkpoints(tmp_path)
    fallback = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=stage1,
        stage2_checkpoint=stage2, device="cpu",
    )
    result = fallback.estimate(
        "question", TaskType.MATH, 5, 5, probe_backend=BrokenProbe(),
        enable_stage2=True, has_small_model_resident=True, time_budget_allows=True,
    )
    assert result["used_stage2"] is False
    assert result["probe_reason"] == "probe_failed"
    assert "probe unavailable" in result["probe_error"]

    strict = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=stage1,
        stage2_checkpoint=stage2, strict_probe_errors=True, device="cpu",
    )
    with pytest.raises(RuntimeError, match="probe unavailable"):
        strict.estimate(
            "question", TaskType.MATH, 5, 5, probe_backend=BrokenProbe(),
            enable_stage2=True, has_small_model_resident=True,
            time_budget_allows=True,
        )


def test_task_guard_disables_probe_for_rejected_and_unknown_tasks(tmp_path):
    stage1, stage2 = _checkpoints(tmp_path)
    state = torch.load(stage2, map_location="cpu", weights_only=False)
    state["cascade_policy_version"] = "task_guard_v1"
    state["task_policies"] = {
        "gsm8k": {"enabled": True, "trigger_threshold": 1.0},
        "mbpp": {"enabled": False, "trigger_threshold": 0.0},
    }
    torch.save(state, stage2)
    estimator = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=stage1,
        stage2_checkpoint=stage2, device="cpu",
    )
    probe = Probe()
    for task in (TaskType.CODE, TaskType.SAFETY):
        result = estimator.estimate(
            "question", task, 5, 5, probe_backend=probe, enable_stage2=True,
            has_small_model_resident=True, time_budget_allows=True,
        )
        assert result["used_stage2"] is False
        assert result["probe_reason"] == "task_policy_disabled"
        assert result["predicted_level"] == result["stage1_predicted_level"]
    assert probe.calls == 0
    assert not estimator.should_probe(0.0, True, True, task_type=TaskType.CODE)
    assert estimator.should_probe(0.5, True, True, task_type=TaskType.MATH)
    result = estimator.estimate(
        "question", TaskType.MATH, 5, 5, probe_backend=probe, enable_stage2=True,
        has_small_model_resident=True, time_budget_allows=True,
    )
    assert result["used_stage2"] is True
    assert probe.calls == 1


@pytest.mark.parametrize("policy", [
    {"enabled": "false", "trigger_threshold": 0.5},
    {"enabled": False, "trigger_threshold": 2.0},
    {"enabled": True, "trigger_threshold": float("nan")},
])
def test_task_policy_metadata_is_validated_not_silently_ignored(tmp_path, policy):
    stage1, stage2 = _checkpoints(tmp_path)
    state = torch.load(stage2, map_location="cpu", weights_only=False)
    state["cascade_policy_version"] = "task_guard_v1"
    state["task_policies"] = {"mbpp": policy}
    torch.save(state, stage2)
    with pytest.raises(ValueError, match="task.*policy|task.*policies"):
        DifficultyEstimator(
            embedding_model=Embedder(), classifier_checkpoint=stage1,
            stage2_checkpoint=stage2, device="cpu",
        )
