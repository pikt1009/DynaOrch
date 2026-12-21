"""Canonical data contracts shared by every WMSched-LLM stage."""

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import hashlib
import math
import re


SCHEMA_VERSION = "1.0"


class TaskType(str, Enum):
    """Task type enumeration."""
    MATH = "math"
    CODE = "code"
    SAFETY = "safety"


class CapabilityLevel(int, Enum):
    """Model capability levels."""
    LEVEL_0 = 0  # 0.6B
    LEVEL_1 = 1  # 1.7B
    LEVEL_2 = 2  # 4B
    LEVEL_3 = 3  # 8B
    BOT = -1     # Failed all models


class QuantizationType(str, Enum):
    """Quantization types."""
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    INT4 = "int4"
    AWQ = "awq"
    GPTQ = "gptq"


class LocationType(str, Enum):
    """Deployment location."""
    CLOUD = "cloud"
    EDGE = "edge"
    PRIVATE = "private"


class RequestSchema(BaseModel):
    """Single request schema."""
    model_config = ConfigDict(frozen=False, validate_assignment=True)

    request_id: str
    task_type: TaskType
    prompt: str
    input_tokens: int
    predicted_output_tokens: int
    deadline_ms: float
    quality_threshold: float = 0.0
    remaining_budget: Optional[int] = None
    privacy_scope: LocationType = LocationType.CLOUD
    parent_id: Optional[str] = None
    arrival_time: float

    @field_validator("input_tokens", "predicted_output_tokens")
    @classmethod
    def check_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Tokens must be positive")
        return v


class ModelInstanceSchema(BaseModel):
    """Model instance definition."""
    model_config = ConfigDict(frozen=True)

    model_id: str
    capability_level: CapabilityLevel
    quantization: QuantizationType
    location: LocationType
    hardware_target: str
    replica_id: int = 0
    revision: str
    local_path: Path
    artifact_hashes: Dict[str, str] = Field(default_factory=dict)
    sha256: Optional[str] = None

    def instance_key(self) -> str:
        """Return a stable key that identifies weights, precision and placement."""
        model = re.sub(r"[^A-Za-z0-9.-]+", "-", self.model_id).strip("-")
        hardware = re.sub(r"[^A-Za-z0-9.-]+", "-", self.hardware_target).strip("-")
        revision = re.sub(r"[^A-Za-z0-9.-]+", "-", self.revision)[:12]
        return (
            f"{model}_{self.quantization.value}_{self.location.value}_"
            f"{hardware}_r{self.replica_id}_{revision}"
        )


class ProfileSchema(BaseModel):
    """Hardware profile for a model instance."""
    model_config = ConfigDict(frozen=False)

    instance_key: str
    hardware: str  # e.g., "RTX_5090", "OrangePi_NPU"
    mean_latency_ms: float
    p95_latency_ms: float
    memory_mb: float
    throughput_tokens_per_sec: float
    energy_mj: Optional[float] = None
    energy_source: Literal["measured", "estimated", "unavailable"] = "unavailable"
    load_time_ms: float = 0.0
    switch_cost_ms: float = 0.0
    prompt_tokens: int = 1
    output_tokens: int = 1
    batch_size: int = 1
    measured_at: datetime
    sample_count: int
    schema_version: str = SCHEMA_VERSION

    @field_validator(
        "mean_latency_ms",
        "p95_latency_ms",
        "memory_mb",
        "throughput_tokens_per_sec",
    )
    @classmethod
    def check_positive_float(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("Profile metrics must be positive")
        return v

    @field_validator("load_time_ms", "switch_cost_ms")
    @classmethod
    def check_non_negative_float(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0:
            raise ValueError("Profile overheads must be finite and non-negative")
        return v

    @field_validator("prompt_tokens", "output_tokens", "batch_size", "sample_count")
    @classmethod
    def check_positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Profile counts must be positive")
        return v

    @model_validator(mode="after")
    def check_energy_semantics(self) -> "ProfileSchema":
        if self.energy_source == "unavailable" and self.energy_mj is not None:
            raise ValueError("energy_mj must be empty when energy_source is unavailable")
        if self.energy_source != "unavailable":
            if self.energy_mj is None or not math.isfinite(self.energy_mj) or self.energy_mj <= 0:
                raise ValueError("energy_mj is required for measured or estimated energy")
        return self


class OutcomeSchema(BaseModel):
    """Generation outcome for training."""
    model_config = ConfigDict(frozen=False)

    request_id: str
    instance_key: str
    prompt_hash: str
    response: str
    quality_score: Optional[float] = None
    task_score: Optional[float] = None
    actual_latency_ms: float
    routing_latency_ms: float = 0.0
    queue_latency_ms: float = 0.0
    inference_latency_ms: float = 0.0
    actual_output_tokens: int
    success: bool
    evaluated: bool = False
    deadline_met: Optional[bool] = None
    quality_met: Optional[bool] = None
    resource_constraints_met: Optional[bool] = None
    safety_passed: Optional[bool] = None
    switch_cost_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @model_validator(mode="after")
    def require_score_for_evaluated_success(self) -> "OutcomeSchema":
        if self.success and self.evaluated and self.task_score is None:
            raise ValueError("task_score is required for a successful evaluated outcome")
        return self

    @staticmethod
    def compute_prompt_hash(prompt: str, decode_config: Dict[str, Any]) -> str:
        """Compute prompt hash for caching."""
        content = prompt + str(sorted(decode_config.items()))
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class DifficultyLabel(BaseModel):
    """Difficulty classification label."""
    model_config = ConfigDict(frozen=False)

    request_id: str
    true_level: CapabilityLevel  # Minimum successful level or BOT
    level_probabilities: Dict[str, float] = Field(default_factory=dict)


class SafetyAttributes(BaseModel):
    """Safety attributes for a request."""
    model_config = ConfigDict(frozen=False)

    content_risk: float  # 0-1, high means unsafe
    privacy_scope: LocationType
    requires_sandbox: bool = False


class ActionMask(BaseModel):
    """Safety action mask."""
    model_config = ConfigDict(frozen=False)

    allowed_instances: List[str]  # instance_keys
    reason: str = ""


class ExperimentResult(BaseModel):
    """Single experiment result."""
    model_config = ConfigDict(frozen=False)

    method: str
    scenario: str
    seed: int
    task_quality: float
    jssr: float
    p95_latency_ms: float
    total_requests: int
    successful_requests: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceEvent(BaseModel):
    """BurstGPT trace event."""
    model_config = ConfigDict(frozen=False)

    timestamp: float
    request_tokens: int
    response_tokens: int
    original_index: int
