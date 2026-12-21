"""Reproducibility manifest helpers."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path
import sys
from typing import Iterable


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifact(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"Artifact hash mismatch for {path}: {actual} != {expected_sha256}")


def build_manifest(artifacts: Iterable[Path], command: list[str], seed: int) -> dict:
    records = {}
    for path in artifacts:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        records[str(path.resolve())] = _sha256(path)
    return {
        "schema_version": "1.0",
        "seed": int(seed),
        "command": list(command),
        "python": sys.version,
        "platform": platform.platform(),
        "artifacts": records,
    }
