import importlib.util
import json
from pathlib import Path

import pytest


def installer():
    path = Path(__file__).parents[1] / "delivery/full_dispatch_update_20261028/install.py"
    spec = importlib.util.spec_from_file_location("full_dispatch_installer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_installer_hash_failure_changes_nothing(tmp_path):
    tool = installer()
    package, root = tmp_path / "package", tmp_path / "project"
    source = package / "payload/src/wmsched_llm/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("new")
    package.joinpath("manifest.json").write_text(json.dumps(dict(files=[dict(
        path="src/wmsched_llm/example.py", sha256="incorrect")])) )
    root.mkdir()
    with pytest.raises(ValueError, match="hash"):
        tool.install(root, package)
    assert list(root.iterdir()) == []


def test_installer_backs_up_source_and_refuses_model_payload(tmp_path):
    tool = installer()
    package, root = tmp_path / "package", tmp_path / "project"
    relative = "src/wmsched_llm/example.py"
    source = package / "payload" / relative
    source.parent.mkdir(parents=True)
    source.write_text("new")
    target = root / relative
    target.parent.mkdir(parents=True)
    target.write_text("old")
    package.joinpath("manifest.json").write_text(json.dumps(dict(files=[dict(path=relative, sha256=tool.sha(source))])))
    report = tool.install(root, package)
    assert target.read_text() == "new"
    assert (Path(report["backup"]) / relative).read_text() == "old"
    package.joinpath("manifest.json").write_text(json.dumps(dict(files=[dict(path="models/best.pt", sha256="bad")])))
    with pytest.raises(ValueError, match="path"):
        tool.install(root, package)
