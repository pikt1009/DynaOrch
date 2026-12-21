import math
from pathlib import Path

from wmsched_llm.evaluation.generate_outcomes import (
    build_task_prompt,
    generate_candidate_outcomes,
)


class FakeBackend:
    def __init__(self, **kwargs):
        self.model_id = kwargs["model_id"]
        self.revision = kwargs["revision"]
        self.quantization = kwargs["quantization"]

    def generate(self, prompt, max_new_tokens=32, temperature=0.0):
        return {
            "response": "def add(a, b):\n    return a + b",
            "input_tokens": 10,
            "output_tokens": 12,
            "inference_latency_ms": 3.0,
        }


def test_mbpp_prompt_does_not_expose_hidden_tests():
    sample = {
        "id": "mbpp_validation_0",
        "text": "Write a function that adds two integers.",
        "test_list": ["assert add(2, 3) == 5"],
    }
    prompt = build_task_prompt("mbpp", sample)
    assert sample["text"] in prompt
    assert sample["test_list"][0] not in prompt


def test_mbpp_generation_can_defer_docker_scoring(tmp_path: Path):
    candidate = {
        "repo_id": "org/model",
        "revision": "abc123",
        "quantization": "bf16",
        "local_path": str(tmp_path / "model"),
    }
    sample = {
        "id": "mbpp_validation_0",
        "text": "Write a function that adds two integers.",
        "test_list": ["assert add(2, 3) == 5"],
    }
    rows = generate_candidate_outcomes(
        candidate=candidate,
        instance_key="model_bf16_cloud_gpu",
        dataset="mbpp",
        split="validation",
        samples=[sample],
        device="cpu",
        cache_dir=tmp_path / "cache",
        existing_keys=set(),
        backend_factory=FakeBackend,
        sandbox=None,
        max_new_tokens=64,
        defer_mbpp_evaluation=True,
    )
    assert len(rows) == 1
    assert math.isnan(rows[0]["task_score"])
    assert rows[0]["evaluator_version"] == "pending-docker"
