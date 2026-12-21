import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import pandas as pd

from wmsched_llm.difficulty import probe_train
from wmsched_llm.difficulty.estimator import OrdinalDifficultyClassifier
from wmsched_llm.difficulty.probe_train import (
    calibrate_cascade_trigger,
    train_stage2_from_tensors,
)


def _offline_inputs(tmp_path):
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    local = tmp_path / "embedding"
    local.mkdir()
    lock = tmp_path / "model_lock.json"
    lock.write_text(json.dumps({"support_models": {"embedding": {
        "model_id": model_id, "local_path": str(local), "revision": "locked-revision",
    }}}), encoding="utf-8")
    checkpoint = tmp_path / "stage1.pt"
    classifier = OrdinalDifficultyClassifier(embedding_dim=2, hidden_dims=[512, 128])
    torch.save({
        "model": classifier.state_dict(), "classifier_type": "ordinal",
        "embedding_model": model_id, "embedding_revision": "locked-revision",
        "output_token_priors": {"gsm8k": 73, "mbpp": 101},
    }, checkpoint)
    return checkpoint, lock, local


def test_stage2_loads_locked_embedding_offline_and_freezes_classifier(tmp_path, monkeypatch):
    checkpoint, lock, local = _offline_inputs(tmp_path)
    calls = []

    class LocalEmbedder:
        def __init__(self, source, **kwargs):
            calls.append((source, kwargs))

        def get_sentence_embedding_dimension(self):
            return 2

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=LocalEmbedder,
    ))
    loader = getattr(probe_train, "_load_stage1_estimator", None)
    assert callable(loader), "Stage-2 must resolve its embedding from the local model lock"
    estimator = loader(checkpoint, lock, "cpu")
    assert calls == [(str(local), {"device": "cpu", "local_files_only": True})]
    assert estimator.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert not estimator.classifier.training
    assert estimator.output_token_priors == {"gsm8k": 73, "mbpp": 101}


@pytest.mark.parametrize("broken", ["lock", "directory", "revision", "model_id"])
def test_stage2_rejects_invalid_embedding_lock_before_loading(tmp_path, monkeypatch, broken):
    checkpoint, lock, local = _offline_inputs(tmp_path)
    if broken == "lock":
        lock.unlink()
    elif broken == "directory":
        local.rmdir()
    else:
        state = json.loads(lock.read_text(encoding="utf-8"))
        state["support_models"]["embedding"][broken] = "different"
        lock.write_text(json.dumps(state), encoding="utf-8")

    def unexpected_load(*args, **kwargs):
        pytest.fail("invalid local metadata must not start model loading")

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=unexpected_load,
    ))
    loader = getattr(probe_train, "_load_stage1_estimator", None)
    assert callable(loader), "missing offline Stage-2 loader"
    with pytest.raises((FileNotFoundError, ValueError)):
        loader(checkpoint, lock, "cpu")


def test_training_entrypoint_uses_explicit_local_lock(tmp_path, monkeypatch):
    checkpoint, lock, _ = _offline_inputs(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text('model_lock: "missing-default.json"\n', encoding="utf-8")
    data = tmp_path / "input.parquet"
    data.touch()
    args = probe_train.build_parser().parse_args([
        "--config", str(config), "--stage1-checkpoint", str(checkpoint),
        "--model-lock", str(lock), "--train-labels", str(data),
        "--val-labels", str(data), "--train-probes", str(data),
        "--val-probes", str(data), "--device", "cpu", "--out-dir", str(tmp_path / "out"),
    ])

    def load_checked(actual_checkpoint, actual_lock, device):
        assert (actual_checkpoint, actual_lock, device) == (checkpoint, lock, "cpu")
        raise RuntimeError("offline loader reached")

    monkeypatch.setattr(probe_train, "_load_stage1_estimator", load_checked)
    with pytest.raises(RuntimeError, match="offline loader reached"):
        probe_train.run(args)


@pytest.fixture
def aligned_case(tmp_path):
    from wmsched_llm.difficulty.estimator import DifficultyEstimator

    class Embedder:
        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            vector = torch.tensor([3.0, 4.0])
            return vector if isinstance(texts, str) else vector.repeat(len(texts), 1)

    checkpoint, lock, _ = _offline_inputs(tmp_path)
    estimator = DifficultyEstimator(
        embedding_model=Embedder(), classifier_checkpoint=checkpoint, device="cpu",
    )
    labels = pd.DataFrame([{
        "dataset": "gsm8k", "split": "validation", "request_id": "r1", "label": "level_1",
    }])
    label_path = tmp_path / "labels.parquet"
    labels.to_parquet(label_path, index=False)
    outcomes = pd.DataFrame([
        {"dataset": "gsm8k", "split": "validation", "request_id": "r1",
         "input_tokens": value, "output_tokens": 999}
        for value in (10, 14)
    ])
    outcome_path = tmp_path / "outcomes.parquet"
    outcomes.to_parquet(outcome_path, index=False)
    label_path.with_suffix(".summary.json").write_text(json.dumps({
        "sources": [{"path": str(outcome_path)}],
    }), encoding="utf-8")
    probe_path = tmp_path / "probes.parquet"
    pd.DataFrame([{
        "dataset": "gsm8k", "split": "validation", "request_id": "r1",
        "protocol_hash": "p", "probe_prefix": "prefix", "input_tokens": 999,
        "output_tokens": 2, "mean_normalized_entropy": 0.4, "mean_confidence": 0.7,
        "probe_latency_ms": 10.0,
    }]).to_parquet(probe_path, index=False)
    data_root = tmp_path / "processed"
    (data_root / "gsm8k").mkdir(parents=True)
    sample = {"id": "r1", "question": "What is 2 plus 2?"}
    (data_root / "gsm8k" / "validation.jsonl").write_text(
        json.dumps(sample) + "\n", encoding="utf-8",
    )
    return estimator, checkpoint, lock, label_path, probe_path, data_root, sample


def test_materialized_stage1_matches_online_and_original_training_features(aligned_case):
    from wmsched_llm.evaluation.generate_outcomes import build_task_prompt
    from wmsched_llm.schemas import TaskType

    estimator, _, _, label_path, probe_path, data_root, sample = aligned_case
    features, targets, probabilities, predictions, _ = probe_train._materialize_features(
        label_path, probe_path, data_root, estimator, {"gsm8k": 73}, 20,
    )
    assert torch.allclose(features[:, :2], torch.tensor([[0.6, 0.8]]))
    assert features[0, -2].item() == pytest.approx(12 / 2048)
    assert features[0, -1].item() == pytest.approx(73 / 2048)
    online = estimator._stage1_details(
        build_task_prompt("gsm8k", sample), TaskType.MATH, 12, 999,
    )
    assert torch.allclose(probabilities, online["probability_tensor"], atol=1e-6)
    assert predictions.tolist() == [online["predicted_index"]]
    assert targets.tolist() == [1]


def test_audit_only_runs_real_feature_pipeline_without_training(tmp_path, monkeypatch, aligned_case):
    estimator, checkpoint, lock, labels, probes, data_root, _ = aligned_case
    tensors = probe_train._materialize_features(
        labels, probes, data_root, estimator, {"gsm8k": 73}, 20,
    )
    truth, predicted = tensors[1].numpy(), tensors[3].numpy()
    reference = tmp_path / "metrics.json"
    reference.write_text(json.dumps({"validation_size": 1, "calibrated": {
        "macro_f1": probe_train._macro_f1(truth, predicted),
        "accuracy": float((truth == predicted).mean()),
        "severe_underestimation_rate": float((predicted <= truth - 2).mean()),
    }}), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("max_probe_tokens: 20\n", encoding="utf-8")
    output = tmp_path / "audit"
    args = probe_train.build_parser().parse_args([
        "--config", str(config), "--stage1-checkpoint", str(checkpoint),
        "--model-lock", str(lock), "--train-labels", str(labels),
        "--val-labels", str(labels), "--train-probes", str(probes),
        "--val-probes", str(probes), "--data-root", str(data_root),
        "--device", "cpu", "--out-dir", str(output), "--audit-only",
    ])
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=lambda *args, **kwargs: estimator.embedding_model,
    ))

    def no_training(**kwargs):
        pytest.fail("--audit-only must not train or overwrite a checkpoint")

    monkeypatch.setattr(probe_train, "train_stage2_from_tensors", no_training)
    result = probe_train.run(args)
    assert result["baseline_matches_reference"]
    assert result["output_token_priors"] == {"gsm8k": 73, "mbpp": 101}
    assert result["validation_probe_latency_ms"] == {"mean": 10.0, "p95": 10.0}
    assert (output / "stage1_audit.json").is_file()
    assert not (output / "best.pt").exists()
    with pytest.raises(FileExistsError, match="not empty"):
        probe_train.run(args)


def test_baseline_audit_rejects_drift(tmp_path):
    targets = torch.tensor([0, 1, 2, 3, 4])
    predictions = targets.clone()
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"validation_size": 5, "calibrated": {
        "macro_f1": 1.0, "accuracy": 1.0, "severe_underestimation_rate": 0.0,
    }}), encoding="utf-8")
    audit = getattr(probe_train, "_audit_stage1", None)
    assert callable(audit), "training must check frozen V6 metrics before fitting Stage 2"
    result = audit(targets, predictions, path)
    assert result["baseline_matches_reference"] is True
    predictions[4] = 0
    with pytest.raises(ValueError, match="baseline.*mismatch"):
        audit(targets, predictions, path)


def test_cascade_calibration_is_deterministic_and_obeys_constraints():
    confidence = [0.95, 0.85, 0.30, 0.20]
    stage1 = [0, 0, 0, 0]
    stage2 = [0, 0, 3, 4]
    targets = [0, 0, 3, 4]

    first = calibrate_cascade_trigger(
        confidence, stage1, stage2, targets,
        max_probe_rate=0.50, max_severe_rate=0.0,
    )
    second = calibrate_cascade_trigger(
        confidence, stage1, stage2, targets,
        max_probe_rate=0.50, max_severe_rate=0.0,
    )

    assert first == second
    assert first.probe_rate == pytest.approx(0.50)
    assert first.severe_underestimation_rate == 0.0
    assert first.trigger_threshold == pytest.approx(0.30)


def test_cascade_calibration_tie_breaks_toward_lower_probe_rate():
    result = calibrate_cascade_trigger(
        stage1_confidence=[0.1, 0.2, 0.9],
        stage1_predictions=[0, 1, 2],
        stage2_predictions=[1, 1, 2],
        targets=[1, 1, 2],
        max_probe_rate=1.0,
        max_severe_rate=0.0,
    )

    assert result.probe_rate == pytest.approx(1 / 3)
    assert result.trigger_threshold == pytest.approx(0.1)


def test_cascade_calibration_fails_when_no_threshold_is_feasible():
    with pytest.raises(ValueError, match="No cascade trigger"):
        calibrate_cascade_trigger(
            stage1_confidence=[0.9, 0.8, 0.7, 0.6],
            stage1_predictions=[0, 0, 0, 0],
            stage2_predictions=[4, 4, 4, 4],
            targets=[4, 4, 4, 4],
            max_probe_rate=0.25,
            max_severe_rate=0.0,
        )


def test_synthetic_training_saves_complete_compatible_checkpoint(tmp_path: Path):
    torch.manual_seed(2026)
    embedding_dim = 2
    input_dim = 2 * embedding_dim + 11
    targets = torch.arange(5).repeat_interleave(20)
    features = torch.zeros(100, input_dim)
    features[torch.arange(100), targets] = 4.0
    features += 0.01 * torch.randn_like(features)
    stage1_probabilities = torch.full((100, 5), 0.05)
    stage1_probabilities[:, 0] = 0.8
    stage1_predictions = torch.zeros(100, dtype=torch.long)
    output = tmp_path / "stage2.pt"

    result = train_stage2_from_tensors(
        train_features=features,
        train_targets=targets,
        validation_features=features,
        validation_targets=targets,
        validation_stage1_probabilities=stage1_probabilities,
        validation_stage1_predictions=stage1_predictions,
        embedding_dim=embedding_dim,
        output_path=output,
        stage1_sha256="a" * 64,
        probe_protocol_hash="b" * 64,
        normalization_metadata={"length_normalization_max": 2048},
        hidden_dims=(16,),
        epochs=80,
        learning_rate=0.02,
        max_probe_rate=1.0,
        max_severe_rate=0.0,
        seed=2026,
    )

    checkpoint = torch.load(output, map_location="cpu", weights_only=False)
    required = {
        "model", "temperature", "decision_thresholds", "trigger_threshold",
        "stage1_sha256", "probe_protocol_hash", "feature_schema",
        "label_names", "normalization_metadata",
    }
    assert required.issubset(checkpoint)
    assert result["cascade_macro_f1"] > result["stage1_macro_f1"]
    assert result["probe_rate"] <= 1.0
    assert result["severe_underestimation_rate"] == 0.0


def test_guard_metrics_do_not_treat_bot_as_an_ordinal_level():
    metrics = getattr(probe_train, "difficulty_guard_metrics", None)
    assert callable(metrics), "bot detection must be separate from ordinal underestimation"
    result = metrics([0, 2, 3, 4], [4, 0, 3, 0])
    assert result["ordinary_severe_underestimation_rate"] == pytest.approx(1 / 3)
    assert result["ordinary_as_bot_rate"] == pytest.approx(1 / 3)
    assert result["bot_miss_rate"] == 1.0
    no_ordinary = metrics([4, 4], [4, 0])
    assert no_ordinary["ordinary_severe_underestimation_rate"] is None
    assert no_ordinary["ordinary_as_bot_rate"] is None


def test_task_guards_reject_bot_inflation_despite_aggregate_gain():
    calibrate = getattr(probe_train, "calibrate_task_triggers", None)
    assert callable(calibrate), "calibration must guard tasks separately"
    policies = calibrate(
        confidence=[0.2] * 8,
        stage1_predictions=[0, 0, 0, 0, 0, 1, 2, 2],
        stage2_predictions=[0, 1, 2, 3, 4, 4, 4, 4],
        targets=[0, 1, 2, 3, 0, 1, 2, 4],
        datasets=["gsm8k"] * 4 + ["mbpp"] * 4,
        max_probe_rate=1.0, max_severe_rate=1.0,
    )
    assert policies["gsm8k"]["enabled"] is True
    assert policies["mbpp"]["enabled"] is False
    assert policies["mbpp"]["cascade"] == policies["mbpp"]["stage1"]


def test_task_calibration_caps_each_tasks_probe_rate_and_prefers_noop():
    calibrate = getattr(probe_train, "calibrate_task_triggers", None)
    assert callable(calibrate)
    policies = calibrate(
        confidence=[0.1, 0.2, 0.3, 0.4],
        stage1_predictions=[0, 0, 0, 0], stage2_predictions=[0, 1, 2, 3],
        targets=[0, 1, 2, 3], datasets=["gsm8k"] * 4,
        max_probe_rate=0.4, max_severe_rate=1.0,
    )
    assert policies["gsm8k"]["probe_rate"] <= 0.4
    noop = calibrate(
        confidence=[0.0, 0.1], stage1_predictions=[0, 1],
        stage2_predictions=[0, 1], targets=[0, 1], datasets=["mbpp"] * 2,
        max_probe_rate=1.0, max_severe_rate=1.0,
    )
    assert noop["mbpp"]["enabled"] is False
    assert noop["mbpp"]["probe_rate"] == 0.0


def test_baseline_fallback_does_not_claim_to_satisfy_a_violated_cap():
    policies = probe_train.calibrate_task_triggers(
        confidence=[0.9, 0.9], stage1_predictions=[0, 0], stage2_predictions=[0, 0],
        targets=[2, 3], datasets=["gsm8k", "gsm8k"],
        max_probe_rate=0.4, max_severe_rate=0.075,
    )
    assert policies["gsm8k"]["enabled"] is False
    assert policies["gsm8k"]["ordinary_severe_cap_satisfied"] is False


def test_guard_calibration_cannot_trade_bot_recall_for_another_gain():
    policies = probe_train.calibrate_task_triggers(
        confidence=[0.1, 0.1, 0.1], stage1_predictions=[0, 0, 4],
        stage2_predictions=[0, 1, 3], targets=[0, 1, 4], datasets=["mbpp"] * 3,
        max_probe_rate=1.0, max_severe_rate=1.0,
    )
    assert policies["mbpp"]["enabled"] is False


def test_recalibration_rejects_test_labels_before_loading_models(tmp_path, monkeypatch):
    runner = getattr(probe_train, "run_frozen", None)
    assert callable(runner), "cached-only calibration/evaluation entrypoint is missing"
    labels = tmp_path / "test.parquet"
    pd.DataFrame([{"dataset": "gsm8k", "split": "test", "request_id": "t",
                   "label": "level_0"}]).to_parquet(labels, index=False)
    args = SimpleNamespace(calibrate_only=True, val_labels=str(labels), val_probes=str(labels))
    monkeypatch.setattr(probe_train, "_load_stage1_estimator", lambda *a: pytest.fail("leak"))
    with pytest.raises(ValueError, match="validation"):
        runner(args)


def test_cached_recalibration_and_frozen_evaluation_do_not_fit_weights(
    tmp_path, monkeypatch, aligned_case,
):
    from wmsched_llm.difficulty.probe_model import FEATURE_SCHEMA, ProbeOrdinalDifficultyClassifier

    estimator, first, lock, labels, probes, data_root, sample = aligned_case
    model = ProbeOrdinalDifficultyClassifier(embedding_dim=2, hidden_dims=[8], dropout=0.0)
    second = tmp_path / "stage2.pt"
    torch.save({
        "model": model.state_dict(), "embedding_dim": 2, "hidden_dims": [8], "dropout": 0.0,
        "temperature": 1.0, "decision_thresholds": [0.0] * 4, "trigger_threshold": 1.0,
        "stage1_sha256": probe_train._sha256(first), "probe_protocol_hash": "p",
        "feature_schema": list(FEATURE_SCHEMA), "label_names": list(probe_train.LABEL_NAMES),
        "embedding_model_id": estimator.embedding_model_name,
        "normalization_metadata": {"prompt_embedding_normalized": True,
            "output_token_priors": estimator.output_token_priors, "max_probe_tokens": 20,
            "length_normalization_max": 2048},
    }, second)
    original_hash = probe_train._sha256(second)
    tensors = probe_train._materialize_features(
        labels, probes, data_root, estimator, estimator.output_token_priors, 20,
    )
    truth, predicted = tensors[1].numpy(), tensors[3].numpy()
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"validation_size": 1, "calibrated": {
        "macro_f1": probe_train._macro_f1(truth, predicted),
        "accuracy": float((truth == predicted).mean()),
        "severe_underestimation_rate": float((predicted <= truth - 2).mean()),
    }}), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("max_probe_rate: 0.4\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=lambda *a, **kw: estimator.embedding_model,
    ))
    def no_fit(*args, **kwargs):
        pytest.fail("frozen modes must not train, fit temperatures, or fit ordinal thresholds")
    monkeypatch.setattr(probe_train, "train_stage2_from_tensors", no_fit)
    monkeypatch.setattr(probe_train, "fit_temperature", no_fit)
    monkeypatch.setattr(probe_train, "fit_ordinal_decision_thresholds", no_fit)
    monkeypatch.setattr(torch.optim, "Adam", no_fit)
    calibrated = tmp_path / "guarded"
    common = ["--config", str(config), "--stage1-checkpoint", str(first),
              "--model-lock", str(lock), "--data-root", str(data_root), "--device", "cpu"]
    args = probe_train.build_parser().parse_args(common + [
        "--stage2-checkpoint", str(second), "--stage1-metrics", str(metrics),
        "--calibrate-only", "--val-labels", str(labels), "--val-probes", str(probes),
        "--out-dir", str(calibrated),
    ])
    result = probe_train.run(args)
    state = torch.load(calibrated / "best.pt", map_location="cpu", weights_only=False)
    assert state["task_policies"]["gsm8k"]["enabled"] is False
    assert state["cascade_policy_version"] == "task_guard_v1"
    assert result["results"]["gsm8k"]["probe_rate"] == 0.0
    assert probe_train._sha256(second) == original_hash
    for name, value in model.state_dict().items():
        assert torch.equal(value, state["model"][name])
    with pytest.raises(FileExistsError, match="not empty"):
        probe_train.run(args)

    test_labels, test_probes, test_outcomes = [tmp_path / f"{name}.parquet" for name in (
        "test_labels", "test_probes", "test_outcomes",
    )]
    pd.read_parquet(labels).assign(split="test").to_parquet(test_labels, index=False)
    pd.read_parquet(probes).assign(split="test").to_parquet(test_probes, index=False)
    source = Path(json.loads(labels.with_suffix(".summary.json").read_text())["sources"][0]["path"])
    pd.read_parquet(source).assign(split="test").to_parquet(test_outcomes, index=False)
    (data_root / "gsm8k" / "test.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    monkeypatch.setattr(probe_train, "calibrate_task_triggers", no_fit)
    evaluated = tmp_path / "evaluation"
    args = probe_train.build_parser().parse_args(common + [
        "--stage2-checkpoint", str(calibrated / "best.pt"), "--evaluate-only",
        "--eval-labels", str(test_labels), "--eval-probes", str(test_probes),
        "--eval-outcomes", str(test_outcomes), "--out-dir", str(evaluated),
    ])
    result = probe_train.run(args)
    assert result["mode"] == "frozen_test_evaluation"
    assert not (evaluated / "best.pt").exists()
    assert result["results"]["gsm8k"]["stage1"] == result["results"]["gsm8k"]["cascade"]
    assert (evaluated / "gsm8k_cascade_confusion.csv").is_file()
    manifest = json.loads((evaluated / "manifest.json").read_text())
    assert manifest["weights_updated"] is False
