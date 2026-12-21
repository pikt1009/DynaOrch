from pathlib import Path

import pytest

from wmsched_llm.evaluation.generator import GroundTruthGenerator, InferenceCache


class FakeBackend:
    model_id = "org/model"
    revision = "abc123"
    quantization = "int8"

    def generate(self, prompt, max_new_tokens=32, **decode):
        return {
            "response": "Final answer: 4",
            "input_tokens": 5,
            "output_tokens": 4,
            "inference_latency_ms": 2.5,
        }


def test_generator_requires_registered_backend(tmp_path):
    generator = GroundTruthGenerator({"model-a": FakeBackend()}, cache_dir=tmp_path)
    with pytest.raises(KeyError, match="not registered"):
        generator.infer("missing", "prompt")


def test_generator_returns_measured_backend_fields(tmp_path):
    generator = GroundTruthGenerator({"model-a": FakeBackend()}, cache_dir=tmp_path)
    result = generator.infer("model-a", "2+2?", max_new_tokens=16)
    assert result["response"] == "Final answer: 4"
    assert result["inference_latency_ms"] == 2.5
    assert "quality_estimate" not in result


def test_cache_key_separates_revision_precision_decode_and_budget(tmp_path):
    cache = InferenceCache(tmp_path)
    common = dict(model_id="m", prompt="p", evaluator_version="gsm8k-v1")
    keys = {
        cache.cache_key(
            **common,
            revision=revision,
            quantization=quantization,
            decode_config={"temperature": temperature},
            max_new_tokens=budget,
        )
        for revision, quantization, temperature, budget in [
            ("a", "int8", 0.0, 16),
            ("b", "int8", 0.0, 16),
            ("a", "int4", 0.0, 16),
            ("a", "int8", 0.2, 16),
            ("a", "int8", 0.0, 32),
        ]
    }
    assert len(keys) == 5
