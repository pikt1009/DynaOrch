import json

import pandas as pd
import pytest

from wmsched_llm.data.preprocess import (
    build_metadata,
    normalize_burstgpt_frame,
    normalized_content_hash,
    validate_disjoint_content,
)


def test_content_hash_normalizes_whitespace_and_test_order():
    left = {"question": "  add  two\n numbers ", "test_list": ["b()", "a()"]}
    right = {"question": "add two numbers", "test_list": ["a()", "b()"]}
    assert normalized_content_hash(left) == normalized_content_hash(right)


def test_leakage_detection_uses_content_not_generated_ids():
    train = [{"id": "train-1", "question": "What is 2 + 2?"}]
    test = [{"id": "test-99", "question": " What  is 2 + 2? "}]
    with pytest.raises(ValueError, match="content leakage"):
        validate_disjoint_content({"train": train, "test": test})


def test_burstgpt_aliases_are_canonicalized():
    raw = pd.DataFrame(
        {"Timestamp": [2, 1], "Prompt tokens": [10, 20], "Completion tokens": [3, 4]}
    )
    normalized = normalize_burstgpt_frame(raw)
    assert normalized.columns.tolist() == ["timestamp", "request_tokens", "response_tokens"]
    assert normalized.timestamp.tolist() == [1, 2]


def test_burstgpt_missing_columns_fail_clearly():
    with pytest.raises(ValueError, match="response_tokens"):
        normalize_burstgpt_frame(pd.DataFrame({"timestamp": [1], "request_tokens": [2]}))


def test_metadata_records_provenance(tmp_path):
    artifact = tmp_path / "data.jsonl"
    artifact.write_text(json.dumps({"x": 1}) + "\n", encoding="utf-8")
    metadata = build_metadata(
        dataset="fixture",
        source="local-fixture",
        revision="abc123",
        seed=7,
        files={"train": artifact},
        row_counts={"train": 1},
    )
    assert metadata["preprocessing_version"]
    assert metadata["seed"] == 7
    assert metadata["files"]["train"]["sha256"]
    assert metadata["files"]["train"]["row_count"] == 1
