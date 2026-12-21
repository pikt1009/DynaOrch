"""Serialization helpers for canonical experiment tables."""

from typing import Iterable, List

import pandas as pd

from .schemas import ProfileSchema


PROFILE_REQUIRED_COLUMNS = {
    "instance_key",
    "hardware",
    "mean_latency_ms",
    "p95_latency_ms",
    "memory_mb",
    "throughput_tokens_per_sec",
    "energy_source",
    "measured_at",
    "sample_count",
}


def profiles_to_frame(profiles: Iterable[ProfileSchema]) -> pd.DataFrame:
    """Serialize validated profiles without legacy column aliases."""
    return pd.DataFrame([profile.model_dump(mode="json") for profile in profiles])


def profiles_from_frame(frame: pd.DataFrame) -> List[ProfileSchema]:
    """Validate and deserialize a canonical profile table."""
    missing = sorted(PROFILE_REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Profile table is missing required columns: {', '.join(missing)}")
    records = frame.to_dict(orient="records")
    for record in records:
        if pd.isna(record.get("energy_mj")):
            record["energy_mj"] = None
    return [ProfileSchema.model_validate(record) for record in records]
