import math
from pathlib import Path

import pytest

from wmsched_llm.evaluation.generate_outcomes import (
    build_task_prompt,
    filter_candidate_records,
    generate_candidate_outcomes,
    load_jsonl,
)


class FakeBackend:
    def __init__(self, **kwargs):
        self.model_id = kwargs["model_id"]
        self.revision = kwargs["revision"]
        self.quantization = kwargs["quantization"]

    def generate(self, prompt, max_new_tokens=32, temperature=0.0):
        return {
            "response": "Final answer: 4",
            "input_tokens": 12,
            "output_tokens": 4,
            "inference_latency_ms": 2.5,
        }


def test_candidate_filter_keeps_only_requested_variant():
    records = [
        {"repo_id": "org/reference", "variant": "reference"},
        {"repo_id": "org/efficient", "variant": "efficient"},
    ]

    selected = filter_candidate_records(records, ["reference"])

    assert [record["repo_id"] for record in selected] == ["org/reference"]


def test_load_jsonl_filters_exact_request_ids(tmp_path: Path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        "\n".join(
            [
                '{"id": "request-0", "question": "zero"}',
                '{"id": "request-1", "question": "one"}',
                '{"id": "request-2", "question": "two"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_jsonl(dataset, request_ids=["request-2", "request-0"])

    assert [row["id"] for row in rows] == ["request-0", "request-2"]


def test_load_jsonl_rejects_missing_requested_id(tmp_path: Path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"id": "request-0", "question": "zero"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="not found"):
        load_jsonl(dataset, request_ids=["request-missing"])


def test_mbpp_prompt_exposes_public_interface_without_reference_solution():
    sample = {
        "text": "Write a function that returns the larger value.",
        "code": "def larger(a, b):\n    return max(a, b)",
        "test_setup_code": "from math import inf",
        "test_list": [
            "assert larger(2, 3) == 3",
            "assert larger(-1, -2) == -1",
        ],
    }

    prompt = build_task_prompt("mbpp", sample)

    assert sample["text"] in prompt
    assert sample["test_setup_code"] in prompt
    assert all(test in prompt for test in sample["test_list"])
    assert sample["code"] not in prompt
    assert "without Markdown fences" in prompt


def test_generation_scores_real_response_and_skips_existing_row(tmp_path: Path):
    candidate = {
        "repo_id": "org/model",
        "revision": "abc123",
        "quantization": "bf16",
        "local_path": str(tmp_path / "model"),
    }
    samples = [
        {"id": "gsm8k_test_0", "question": "What is 2 + 2?", "answer": "#### 4"},
        {"id": "gsm8k_test_1", "question": "What is 3 + 1?", "answer": "#### 4"},
    ]

    rows = generate_candidate_outcomes(
        candidate=candidate,
        instance_key="model_bf16_cloud_gpu",
        dataset="gsm8k",
        split="test",
        samples=samples,
        device="cpu",
        cache_dir=tmp_path / "cache",
        existing_keys={("gsm8k_test_0", "model_bf16_cloud_gpu")},
        backend_factory=FakeBackend,
        sandbox=None,
        max_new_tokens=64,
    )

    assert len(rows) == 1
    assert rows[0]["request_id"] == "gsm8k_test_1"
    assert rows[0]["instance_key"] == "model_bf16_cloud_gpu"
    assert rows[0]["task_score"] == 1.0
    assert rows[0]["inference_latency_ms"] == 2.5
    assert rows[0]["dataset"] == "gsm8k"
    assert rows[0]["split"] == "test"


def test_mbpp_generation_can_defer_docker_evaluation(tmp_path: Path):
    candidate = {
        "repo_id": "org/model",
        "revision": "abc123",
        "quantization": "bf16",
        "local_path": str(tmp_path / "model"),
    }
    samples = [
        {
            "id": "mbpp_validation_0",
            "text": "Write a function that returns the larger value.",
            "test_setup_code": "",
            "test_list": ["assert larger(2, 3) == 3"],
        }
    ]

    rows = generate_candidate_outcomes(
        candidate=candidate,
        instance_key="model_bf16_cloud_gpu",
        dataset="mbpp",
        split="validation",
        samples=samples,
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
    assert rows[0]["evaluated_at"] == ""
