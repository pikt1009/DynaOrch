import pytest
import torch

from wmsched_llm.difficulty.probe_model import (
    ProbeOrdinalDifficultyClassifier,
    build_probe_features,
    ordinal_logits_to_class_probabilities,
)


def test_build_probe_features_has_stable_order_and_dimension():
    prompt = torch.tensor([[1.0, 2.0]])
    stage1 = torch.tensor([[0.1, 0.2, 0.3, 0.15, 0.25]])
    prefix = torch.tensor([[3.0, 4.0]])

    features = build_probe_features(
        prompt_embedding=prompt,
        stage1_probabilities=stage1,
        prefix_embedding=prefix,
        probe_statistics={
            "mean_normalized_entropy": torch.tensor([[0.6]]),
            "mean_confidence": torch.tensor([[0.7]]),
            "token_ratio": torch.tensor([[0.8]]),
        },
        task_type=torch.tensor([[1.0]]),
        input_length=torch.tensor([[0.2]]),
        output_length=torch.tensor([[0.4]]),
    )

    expected = torch.tensor(
        [[1.0, 2.0, 0.1, 0.2, 0.3, 0.15, 0.25, 3.0, 4.0,
          0.6, 0.7, 0.8, 1.0, 0.2, 0.4]]
    )
    assert features.shape == (1, 15)
    assert torch.allclose(features, expected)


def test_build_probe_features_rejects_bad_batch_and_nonfinite_values():
    common = dict(
        prompt_embedding=torch.zeros(2, 3),
        stage1_probabilities=torch.full((2, 5), 0.2),
        prefix_embedding=torch.zeros(2, 3),
        probe_statistics={
            "mean_normalized_entropy": torch.zeros(2, 1),
            "mean_confidence": torch.ones(2, 1),
            "token_ratio": torch.ones(2, 1),
        },
        task_type=torch.zeros(2, 1),
        input_length=torch.zeros(2, 1),
        output_length=torch.zeros(2, 1),
    )

    with pytest.raises(ValueError, match="batch"):
        build_probe_features(**{**common, "prefix_embedding": torch.zeros(1, 3)})

    bad = common.copy()
    bad["input_length"] = torch.tensor([[float("nan")], [0.0]])
    with pytest.raises(ValueError, match="finite"):
        build_probe_features(**bad)


def test_probe_ordinal_model_has_ordered_thresholds_and_valid_probabilities():
    model = ProbeOrdinalDifficultyClassifier(
        embedding_dim=2,
        hidden_dims=[8, 4],
        dropout=0.0,
    )
    logits = model(torch.randn(6, 15))
    thresholds = model.ordered_thresholds()
    probabilities = ordinal_logits_to_class_probabilities(logits)

    assert logits.shape == (6, 4)
    assert thresholds.shape == (4,)
    assert torch.all(thresholds[1:] > thresholds[:-1])
    assert probabilities.shape == (6, 5)
    assert torch.all(probabilities >= 0)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(6), atol=1e-6)


def test_probe_model_rejects_wrong_feature_dimension():
    model = ProbeOrdinalDifficultyClassifier(embedding_dim=2, hidden_dims=[8])
    with pytest.raises(ValueError, match="feature dimension"):
        model(torch.randn(2, 14))
