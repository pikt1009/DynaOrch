from pathlib import Path

import yaml

from wmsched_llm.models.download import ModelRegistry, resolve_registry


def write_config(tmp_path: Path) -> Path:
    config = {
        "candidates": [
            {
                "level": 0,
                "reference": {"repo_id": "org/base", "quantization": "bf16"},
                "efficient": {"repo_id": "org/base-int8", "quantization": "int8"},
            },
            {
                "level": 1,
                "reference": {"repo_id": "org/large", "quantization": "bf16"},
                "efficient": {"repo_id": "org/missing-int4", "quantization": "int4"},
            },
        ]
    }
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_registry_expands_reference_and_efficient_variants(tmp_path):
    registry = ModelRegistry(write_config(tmp_path))
    variants = registry.get_candidates()
    assert [item["variant"] for item in variants] == [
        "reference",
        "efficient",
        "reference",
        "efficient",
    ]


def test_unavailable_variant_is_reported_without_fp16_fallback(tmp_path):
    registry = ModelRegistry(write_config(tmp_path))

    def resolver(repo_id, revision, local_root):
        if "missing" in repo_id:
            raise FileNotFoundError(repo_id)
        target = local_root / repo_id.replace("/", "--")
        target.mkdir(parents=True)
        (target / "config.json").write_text("{}", encoding="utf-8")
        return "resolved-sha", target

    lock = resolve_registry(registry, tmp_path / "models", resolver=resolver)
    missing = next(item for item in lock["candidates"] if item["repo_id"] == "org/missing-int4")
    assert missing["status"] == "unavailable"
    assert missing["quantization"] == "int4"
    assert missing["local_path"] is None

    available = next(item for item in lock["candidates"] if item["repo_id"] == "org/base-int8")
    assert available["revision"] == "resolved-sha"
    assert available["local_path"]
    assert available["artifact_hashes"]["config.json"]
