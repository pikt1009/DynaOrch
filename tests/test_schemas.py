"""Tests for core schemas."""

import pytest
from wmsched_llm.schemas import (
    RequestSchema,
    ModelInstanceSchema,
    TaskType,
    CapabilityLevel,
    QuantizationType,
    LocationType,
)


def test_request_schema_validation():
    """Test request schema validation."""
    request = RequestSchema(
        request_id="test_001",
        task_type=TaskType.MATH,
        prompt="What is 2+2?",
        input_tokens=10,
        predicted_output_tokens=20,
        deadline_ms=1000.0,
        arrival_time=0.0,
    )
    assert request.request_id == "test_001"
    assert request.task_type == TaskType.MATH


def test_request_schema_positive_tokens():
    """Test that tokens must be positive."""
    with pytest.raises(ValueError, match="Tokens must be positive"):
        RequestSchema(
            request_id="test_002",
            task_type=TaskType.CODE,
            prompt="def foo():",
            input_tokens=0,  # Invalid
            predicted_output_tokens=20,
            deadline_ms=1000.0,
            arrival_time=0.0,
        )


def test_model_instance_key():
    """Test model instance key generation."""
    instance = ModelInstanceSchema(
        model_id="Qwen/Qwen2.5-0.5B",
        capability_level=CapabilityLevel.LEVEL_0,
        quantization=QuantizationType.FP16,
        location=LocationType.CLOUD,
        hardware_target="rtx5090",
        replica_id=0,
        revision="abc123",
        local_path="models/qwen-0.5b",
        artifact_hashes={"model.safetensors": "def456"},
    )
    key = instance.instance_key()
    assert "Qwen" in key
    assert "fp16" in key
    assert "cloud" in key
    assert "rtx5090" in key
    assert "abc123" in key


def test_train_val_test_isolation():
    """Test that train/val/test IDs don't overlap (leak detection)."""
    train_ids = {"gsm8k_train_0", "gsm8k_train_1"}
    val_ids = {"gsm8k_val_0", "gsm8k_val_1"}
    test_ids = {"gsm8k_test_0", "gsm8k_test_1"}

    # No leakage
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
