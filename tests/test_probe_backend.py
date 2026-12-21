import math
from types import SimpleNamespace

import pytest
import torch

from wmsched_llm.backends.transformers_backend import (
    TransformersBackend,
    summarize_token_scores,
)


def test_summarize_token_scores_matches_known_distribution():
    scores = [torch.tensor([[0.0, 0.0]]), torch.tensor([[4.0, 0.0]])]

    result = summarize_token_scores(scores, vocab_size=2)

    peaked_probability = math.exp(4.0) / (math.exp(4.0) + 1.0)
    peaked_entropy = -(
        peaked_probability * math.log(peaked_probability)
        + (1.0 - peaked_probability) * math.log(1.0 - peaked_probability)
    ) / math.log(2.0)
    expected_entropy = (1.0 + peaked_entropy) / 2.0
    expected_confidence = (0.5 + peaked_probability) / 2
    assert result["mean_normalized_entropy"] == pytest.approx(expected_entropy)
    assert result["mean_confidence"] == pytest.approx(expected_confidence)


def test_summarize_token_scores_returns_finite_empty_defaults():
    assert summarize_token_scores([], vocab_size=10) == {
        "mean_normalized_entropy": 0.0,
        "mean_confidence": 0.0,
    }


class _Batch(dict):
    @property
    def input_ids(self):
        return self["input_ids"]

    def to(self, device):
        return self


class _Tokenizer:
    chat_template = None
    eos_token_id = 0
    vocab_size = 3

    def __call__(self, prompt, return_tensors="pt"):
        return _Batch(input_ids=torch.tensor([[1, 2]]))

    def decode(self, tokens, skip_special_tokens=True):
        return "probe prefix"


class _Model:
    def generate(self, **kwargs):
        return SimpleNamespace(
            sequences=torch.tensor([[1, 2, 2, 1]]),
            scores=(torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[2.0, 0.0, 0.0]])),
        )


def test_probe_returns_diagnostic_contract():
    backend = object.__new__(TransformersBackend)
    backend.tokenizer = _Tokenizer()
    backend.model = _Model()
    backend.device = "cpu"
    backend._torch = torch

    result = backend.probe("question", max_new_tokens=20)

    assert set(result) == {
        "response",
        "input_tokens",
        "output_tokens",
        "inference_latency_ms",
        "mean_normalized_entropy",
        "mean_confidence",
    }
    assert result["response"] == "probe prefix"
    assert result["input_tokens"] == 2
    assert result["output_tokens"] == 2
    assert 0.0 <= result["mean_normalized_entropy"] <= 1.0
    assert 0.0 <= result["mean_confidence"] <= 1.0
