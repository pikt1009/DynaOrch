"""Validated project-level configuration."""

from pathlib import Path
from typing import List

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import ModelInstanceSchema, SCHEMA_VERSION


class ProjectConfig(BaseModel):
    """Candidate pool and artifact requirements for a reproducible run."""

    model_config = ConfigDict(validate_assignment=True)

    candidates: List[ModelInstanceSchema] = Field(min_length=1)
    require_files: bool = False
    schema_version: str = SCHEMA_VERSION

    @model_validator(mode="after")
    def validate_candidates(self) -> "ProjectConfig":
        keys = [candidate.instance_key() for candidate in self.candidates]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise ValueError(f"Duplicate instance_key values: {duplicates}")

        if self.require_files:
            for candidate in self.candidates:
                path = Path(candidate.local_path)
                if not path.exists():
                    raise ValueError(f"Model artifact path does not exist: {path}")
                if not candidate.artifact_hashes and not candidate.sha256:
                    raise ValueError(
                        f"Model artifact hashes are required for {candidate.instance_key()}"
                    )
        return self
