from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from wmsched_llm.config import ProjectConfig
from wmsched_llm.contracts import profiles_from_frame, profiles_to_frame
from wmsched_llm.schemas import (
    CapabilityLevel,
    LocationType,
    ModelInstanceSchema,
    OutcomeSchema,
    ProfileSchema,
    QuantizationType,
)


def make_instance(**overrides):
    values = {
        "model_id": "Qwen/Qwen3-0.6B",
        "capability_level": CapabilityLevel.LEVEL_0,
        "quantization": QuantizationType.INT8,
        "location": LocationType.EDGE,
        "hardware_target": "orange-pi-ai-pro",
        "replica_id": 0,
        "revision": "0123456789abcdef",
        "local_path": Path("models/qwen3-0.6b-int8"),
        "artifact_hashes": {"weights.bin": "a" * 64},
    }
    values.update(overrides)
    return ModelInstanceSchema(**values)


def make_profile(**overrides):
    values = {
        "instance_key": make_instance().instance_key(),
        "hardware": "orange-pi-ai-pro",
        "mean_latency_ms": 25.0,
        "p95_latency_ms": 32.0,
        "memory_mb": 1024.0,
        "throughput_tokens_per_sec": 18.0,
        "energy_mj": None,
        "energy_source": "unavailable",
        "load_time_ms": 900.0,
        "switch_cost_ms": 15.0,
        "prompt_tokens": 64,
        "output_tokens": 32,
        "batch_size": 1,
        "measured_at": datetime.now(timezone.utc),
        "sample_count": 20,
    }
    values.update(overrides)
    return ProfileSchema(**values)


def test_profile_rejects_nan_latency():
    with pytest.raises(ValidationError):
        make_profile(mean_latency_ms=float("nan"))


def test_profile_requires_energy_for_measured_source():
    with pytest.raises(ValidationError):
        make_profile(energy_source="measured", energy_mj=None)


def test_profile_rejects_energy_when_marked_unavailable():
    with pytest.raises(ValidationError):
        make_profile(energy_source="unavailable", energy_mj=12.0)


def test_profile_dataframe_round_trip_uses_canonical_fields():
    profile = make_profile()
    frame = profiles_to_frame([profile])

    assert "instance_key" in frame.columns
    assert "memory_mb" in frame.columns
    assert "model_reference" not in frame.columns
    restored = profiles_from_frame(frame)
    assert restored == [profile]


def test_profile_dataframe_normalizes_csv_nan_for_unavailable_energy():
    frame = profiles_to_frame([make_profile()])
    frame.loc[0, "energy_mj"] = float("nan")

    restored = profiles_from_frame(frame)

    assert restored[0].energy_mj is None


def test_profile_dataframe_rejects_missing_instance_key():
    frame = pd.DataFrame([{"mean_latency_ms": 1.0}])
    with pytest.raises(ValueError, match="instance_key"):
        profiles_from_frame(frame)


def test_successful_evaluated_outcome_requires_task_score():
    with pytest.raises(ValidationError, match="task_score"):
        OutcomeSchema(
            request_id="r1",
            instance_key=make_instance().instance_key(),
            prompt_hash="f" * 16,
            response="4",
            actual_latency_ms=10.0,
            actual_output_tokens=1,
            success=True,
            evaluated=True,
        )


def test_project_config_rejects_duplicate_instance_keys():
    candidate = make_instance()
    with pytest.raises(ValidationError, match="Duplicate instance_key"):
        ProjectConfig(candidates=[candidate, candidate])


def test_project_config_checks_required_artifacts(tmp_path):
    missing = tmp_path / "missing-model"
    with pytest.raises(ValidationError, match="does not exist"):
        ProjectConfig(
            candidates=[make_instance(local_path=missing)],
            require_files=True,
        )
