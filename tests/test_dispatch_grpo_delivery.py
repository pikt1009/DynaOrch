import importlib.util
import json
from pathlib import Path

import pytest


def installer():
    path = Path(__file__).parents[1] / "delivery/dispatch_grpo_update_20261028/install.py"
    spec = importlib.util.spec_from_file_location("dispatch_grpo_installer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package(tmp_path, paths):
    tool = installer()
    root, folder = tmp_path / "project", tmp_path / "package"
    root.mkdir()
    files = []
    for name, content in paths.items():
        path = folder / "payload" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        files.append(dict(path=name, sha256=tool.sha(path)))
    (folder / "manifest.json").write_text(json.dumps(dict(files=files)))
    return tool, root, folder


def test_new_grpo_installer_does_not_overwrite_existing_initialization(tmp_path):
    name = "artifacts/multinode/dispatch_grpo_init_20261028/warmstart.pt"
    tool, root, folder = package(tmp_path, {"src/wmsched_llm/new.py": b"new", name: b"new"})
    target = root / name
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="immutable"):
        tool.install(root, folder)
    assert not (root / "src").exists() and target.read_bytes() == b"existing"


def test_new_grpo_installer_validates_every_hash_before_modifying_sources(tmp_path):
    tool, root, folder = package(tmp_path, {"src/wmsched_llm/new.py": b"new", "configs/new.yaml": b"yes"})
    (folder / "payload/configs/new.yaml").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash"):
        tool.install(root, folder)
    assert list(root.iterdir()) == []


def test_new_grpo_installer_backs_up_sources_and_is_idempotent(tmp_path):
    name = "src/wmsched_llm/new.py"
    tool, root, folder = package(tmp_path, {name: b"new"})
    target = root / name
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    first = tool.install(root, folder)
    assert (Path(first["backup"]) / name).read_bytes() == b"old"
    assert target.read_bytes() == b"new"
    assert tool.install(root, folder)["changed_files"] == 0
