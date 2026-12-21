from pathlib import Path

import pytest

from wmsched_llm.evaluation.manifest import build_manifest, verify_artifact


def test_manifest_records_and_verifies_artifact_hash(tmp_path):
    artifact = tmp_path / "profile.csv"
    artifact.write_text("x\n1\n", encoding="utf-8")
    manifest = build_manifest([artifact], command=["python", "run.py"], seed=4)
    assert manifest["artifacts"][str(artifact.resolve())]
    verify_artifact(artifact, manifest["artifacts"][str(artifact.resolve())])


def test_manifest_rejects_changed_artifact(tmp_path):
    artifact = tmp_path / "a.txt"
    artifact.write_text("one", encoding="utf-8")
    manifest = build_manifest([artifact], command=[], seed=0)
    artifact.write_text("two", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_artifact(artifact, manifest["artifacts"][str(artifact.resolve())])
