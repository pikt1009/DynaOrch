import json
from pathlib import Path

import pandas as pd
import pytest
import numpy as np
import torch

from wmsched_llm.difficulty.train import (
    LABEL_NAMES,
    build_training_records,
    difficulty_training_loss,
    inverse_frequency_weights,
    fit_ordinal_decision_thresholds,
    multi_label_hierarchical_loss,
    ordinal_targets,
    resolve_outcome_paths,
    sqrt_inverse_frequency_weights,
)
from wmsched_llm.difficulty.estimator import (
    DifficultyClassifierStage1,
    DifficultyEstimator,
    OrdinalDifficultyClassifier,
    ordinal_logits_to_class_probabilities,
    ordinal_logits_to_predictions,
)
from wmsched_llm.schemas import TaskType


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_resolve_outcomes_from_label_summary(tmp_path):
    labels_path = tmp_path / "labels.parquet"
    labels_path.touch()
    first = tmp_path / "gsm.parquet"
    second = tmp_path / "mbpp.parquet"
    first.touch()
    second.touch()
    labels_path.with_suffix(".summary.json").write_text(
        json.dumps({"sources": [{"path": str(first)}, {"path": str(second)}]}),
        encoding="utf-8",
    )

    assert resolve_outcome_paths(labels_path, None) == [first, second]


def test_build_records_uses_train_output_priors_for_validation(tmp_path):
    data_root = tmp_path / "processed"
    _write_jsonl(
        data_root / "gsm8k" / "train.jsonl",
        [{"id": "gsm8k_train_0", "question": "What is 1+1?", "answer": "#### 2"}],
    )
    _write_jsonl(
        data_root / "mbpp" / "validation.jsonl",
        [
            {
                "id": "mbpp_validation_0",
                "text": "Return one.",
                "test_setup_code": "",
                "test_list": ["assert answer() == 1"],
            }
        ],
    )

    train_labels = pd.DataFrame(
        [{"dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_0", "label": "level_0"}]
    )
    train_outcomes = pd.DataFrame(
        [
            {"dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_0", "input_tokens": 18, "output_tokens": 40},
            {"dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_0", "input_tokens": 18, "output_tokens": 60},
        ]
    )
    train_records, priors = build_training_records(
        train_labels, train_outcomes, data_root
    )

    assert priors == {"gsm8k": 50}
    assert train_records.loc[0, "input_tokens"] == 18
    assert train_records.loc[0, "predicted_output_tokens"] == 50
    assert "Final answer" in train_records.loc[0, "prompt"]

    validation_labels = pd.DataFrame(
        [{"dataset": "mbpp", "split": "validation", "request_id": "mbpp_validation_0", "label": "bot"}]
    )
    validation_outcomes = pd.DataFrame(
        [
            {"dataset": "mbpp", "split": "validation", "request_id": "mbpp_validation_0", "input_tokens": 31, "output_tokens": 999},
        ]
    )
    validation_records, returned_priors = build_training_records(
        validation_labels,
        validation_outcomes,
        data_root,
        output_token_priors={"mbpp": 77},
    )

    assert returned_priors == {"mbpp": 77}
    assert validation_records.loc[0, "predicted_output_tokens"] == 77
    assert validation_records.loc[0, "label_index"] == LABEL_NAMES.index("bot")
    assert "public tests" in validation_records.loc[0, "prompt"]


def test_build_records_rejects_missing_request(tmp_path):
    labels = pd.DataFrame(
        [{"dataset": "gsm8k", "split": "train", "request_id": "missing", "label": "level_0"}]
    )
    outcomes = pd.DataFrame(
        [{"dataset": "gsm8k", "split": "train", "request_id": "missing", "input_tokens": 4, "output_tokens": 4}]
    )
    _write_jsonl(
        tmp_path / "gsm8k" / "train.jsonl",
        [{"id": "different", "question": "x", "answer": "#### 1"}],
    )

    with pytest.raises(ValueError, match="missing processed requests"):
        build_training_records(labels, outcomes, tmp_path)


def test_sqrt_inverse_frequency_weights_are_finite_and_mean_one():
    labels = np.asarray([0, 0, 0, 0, 1, 1, 2, 3, 4, 4])
    weights = sqrt_inverse_frequency_weights(labels, num_classes=5)

    assert np.isfinite(weights).all()
    assert weights.mean() == pytest.approx(1.0)
    assert weights[2] == pytest.approx(weights[3])
    assert weights[2] > weights[1] > weights[0]


def test_class_weights_reject_missing_training_class():
    with pytest.raises(ValueError, match="missing classes"):
        sqrt_inverse_frequency_weights(np.asarray([0, 1, 2, 4]), num_classes=5)


def test_inverse_frequency_equalizes_total_class_weight():
    labels = np.asarray([0, 0, 0, 0, 1, 1, 2, 3, 4, 4])
    weights = inverse_frequency_weights(labels, num_classes=5)
    counts = np.bincount(labels, minlength=5)

    assert np.isfinite(weights).all()
    assert weights.mean() == pytest.approx(1.0)
    assert counts[0] * weights[0] == pytest.approx(counts[3] * weights[3])


def test_underestimation_penalty_is_larger_for_more_severe_under_routing():
    labels = torch.tensor([3])
    class_weights = torch.ones(5)
    predicts_level_0 = torch.tensor([[4.0, 0.0, 0.0, 0.0, 0.0]])
    predicts_level_2 = torch.tensor([[0.0, 0.0, 4.0, 0.0, 0.0]])

    far_loss = difficulty_training_loss(
        predicts_level_0,
        labels,
        class_weights,
        underestimation_penalty=0.2,
        label_smoothing=0.0,
    )
    near_loss = difficulty_training_loss(
        predicts_level_2,
        labels,
        class_weights,
        underestimation_penalty=0.2,
        label_smoothing=0.0,
    )

    assert far_loss.item() > near_loss.item()


def test_estimator_loads_checkpoint_normalization_metadata(tmp_path):
    class Embedder:
        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, text, convert_to_tensor=True):
            return torch.ones(4)

    model = DifficultyClassifierStage1(embedding_dim=4)
    checkpoint = tmp_path / "difficulty.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "temperature": 1.7,
            "length_normalization_max": 1024,
            "label_names": list(LABEL_NAMES),
        },
        checkpoint,
    )
    estimator = DifficultyEstimator(
        embedding_model=Embedder(),
        classifier_checkpoint=checkpoint,
        device="cpu",
    )

    assert estimator.calibration_temperature == pytest.approx(1.7)
    assert estimator.normalize_length(512) == pytest.approx(0.5)


def test_ordinal_head_produces_ordered_cumulative_and_valid_class_probabilities():
    model = OrdinalDifficultyClassifier(embedding_dim=4, hidden_dims=[8], dropout=0.0)
    logits = model(
        torch.randn(6, 4),
        torch.zeros(6, 1),
        torch.full((6, 1), 0.1),
        torch.full((6, 1), 0.2),
    )
    cumulative = torch.sigmoid(logits)
    probabilities = ordinal_logits_to_class_probabilities(logits)

    assert logits.shape == (6, 4)
    assert torch.all(cumulative[:, :-1] >= cumulative[:, 1:])
    assert torch.all(probabilities >= 0)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(6), atol=1e-6)


def test_ordinal_decoder_uses_threshold_crossings_instead_of_probability_mode():
    logits = torch.tensor(
        [
            [0.10, -0.10, -0.20, -0.30],
            [0.30, 0.20, 0.10, -0.10],
        ]
    )
    probability_modes = ordinal_logits_to_class_probabilities(logits).argmax(dim=1)

    assert probability_modes.tolist() == [0, 4]
    assert ordinal_logits_to_predictions(logits).tolist() == [1, 3]


def test_threshold_calibration_corrects_shifted_ordinal_boundaries():
    labels = np.repeat(np.arange(5), 4)
    ideal = np.stack(
        [
            np.where(labels > threshold, 1.0, -1.0)
            for threshold in range(4)
        ],
        axis=1,
    )
    logits = ideal + np.asarray([0.0, 1.2, 1.2, 0.0])

    thresholds = fit_ordinal_decision_thresholds(
        logits,
        labels,
        grid_size=21,
        passes=3,
        severe_underestimation_penalty=0.25,
        max_severe_underestimation_rate=0.0,
    )
    predictions = ordinal_logits_to_predictions(
        torch.tensor(logits), torch.tensor(thresholds)
    ).numpy()

    assert thresholds.shape == (4,)
    assert np.array_equal(predictions, labels)
    assert (predictions <= labels - 2).mean() == 0.0


def test_ordinal_targets_encode_exceedance_thresholds():
    labels = torch.tensor([0, 1, 2, 3, 4])
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )

    assert torch.equal(ordinal_targets(labels), expected)


def test_estimator_loads_ordinal_checkpoint(tmp_path):
    class Embedder:
        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, text, convert_to_tensor=True):
            return torch.ones(4)

    model = OrdinalDifficultyClassifier(embedding_dim=4)
    checkpoint = tmp_path / "ordinal.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "classifier_type": "ordinal",
            "temperature": 1.0,
            "label_names": list(LABEL_NAMES),
        },
        checkpoint,
    )
    estimator = DifficultyEstimator(
        embedding_model=Embedder(),
        classifier_checkpoint=checkpoint,
        device="cpu",
    )
    probabilities, confidence = estimator.estimate_stage1(
        "question", TaskType.MATH, 8, 16
    )

    assert estimator.classifier_type == "ordinal"
    assert set(probabilities) == set(LABEL_NAMES)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert 0.0 <= confidence <= 1.0


def test_estimator_decodes_ordinal_probabilities_by_cumulative_thresholds():
    class Embedder:
        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, text, convert_to_tensor=True):
            return torch.ones(4)

    estimator = DifficultyEstimator(
        embedding_model=Embedder(),
        mode="training",
        classifier_type="ordinal",
        device="cpu",
    )
    estimator.estimate_stage1 = lambda *args, **kwargs: (
        {
            "level_0": 0.475,
            "level_1": 0.050,
            "level_2": 0.025,
            "level_3": 0.024,
            "bot": 0.426,
        },
        0.475,
    )

    result = estimator.estimate("question", TaskType.MATH, 8, 16)

    assert result["predicted_level"] == "level_1"


def test_multi_label_hierarchical_loss_bot_samples_only():
    """All-bot batch also supplies negative auxiliary success targets."""
    logits = torch.zeros(4, 9)
    labels = torch.tensor([4, 4, 4, 4])
    passed = torch.zeros(4, 4)
    level_w = torch.ones(4)
    bot_w = torch.ones(2)

    loss = multi_label_hierarchical_loss(logits, labels, passed, level_w, bot_w)

    assert torch.isfinite(loss)
    assert loss.item() > 0.0


def test_multi_label_hierarchical_loss_ordinary_samples_only():
    """Ordinary requests supervise the difficulty and independent success heads."""
    logits = torch.zeros(4, 9)
    labels = torch.tensor([0, 1, 2, 3])
    passed = torch.tensor([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    level_w = torch.ones(4)
    bot_w = torch.ones(2)

    loss = multi_label_hierarchical_loss(logits, labels, passed, level_w, bot_w)

    assert torch.isfinite(loss)
    assert loss.item() > 0.0


def test_multi_label_hierarchical_loss_task_conditioned():
    """Task-conditioned weights (2-D tensors) accepted without error."""
    batch = 6
    logits = torch.randn(batch, 9)
    labels = torch.tensor([0, 1, 4, 2, 3, 4])
    passed = torch.randint(0, 2, (batch, 4)).float()
    level_w = torch.ones(2, 4)
    bot_w = torch.ones(2, 2)
    task_codes = torch.tensor([0, 0, 0, 1, 1, 1])

    loss = multi_label_hierarchical_loss(
        logits, labels, passed, level_w, bot_w, task_codes=task_codes
    )

    assert torch.isfinite(loss)


def test_multi_label_hierarchical_loss_gradients_flow():
    """Gradients must flow back through both bot and level heads."""
    logits = torch.randn(6, 9, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 4, 0])
    passed = torch.randint(0, 2, (6, 4)).float()
    level_w = torch.ones(4)
    bot_w = torch.ones(2)

    loss = multi_label_hierarchical_loss(logits, labels, passed, level_w, bot_w)
    loss.backward()

    assert logits.grad is not None
    # Both bot head (col 4) and level heads (cols 0-3) should receive gradient
    assert logits.grad[:, 4].abs().sum() > 0
    assert logits.grad[:, :4].abs().sum() > 0
    assert logits.grad[:, 5:].abs().sum() > 0


def test_build_records_includes_passed_level_columns(tmp_path):
    """build_training_records preserves passed_level_k and is_bot when present."""
    def _write_jsonl(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for r in rows:
                import json
                f.write(json.dumps(r) + "\n")

    _write_jsonl(
        tmp_path / "gsm8k" / "train.jsonl",
        [{"id": "gsm8k_train_0", "question": "1+1?", "answer": "#### 2"}],
    )
    labels = pd.DataFrame([{
        "dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_0",
        "label": "level_1",
        "passed_level_0": 1.0, "passed_level_1": 0.0,
        "passed_level_2": 0.0, "passed_level_3": 0.0,
        "is_bot": False,
    }])
    outcomes = pd.DataFrame([{
        "dataset": "gsm8k", "split": "train", "request_id": "gsm8k_train_0",
        "input_tokens": 18, "output_tokens": 50,
    }])

    records, _ = build_training_records(labels, outcomes, tmp_path)

    assert "passed_level_0" in records.columns
    assert records.loc[0, "passed_level_0"] == pytest.approx(1.0)
    assert records.loc[0, "passed_level_1"] == pytest.approx(0.0)
    assert records.loc[0, "is_bot"] is False or records.loc[0, "is_bot"] == False
