"""Build a verified source snapshot plus immutable existing FIT initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(workspace, source, output):
    workspace, source, output = map(lambda p: Path(p).resolve(), (workspace, source, output))
    name = "dispatch_grpo_update_20261028"
    package = output / name
    package.mkdir(parents=True, exist_ok=False)
    payload = package / "payload"
    files = []
    for directory, extension in (("src", "*.py"), ("tests", "*.py"), ("configs", "*.yaml")):
        files.extend(workspace.joinpath(directory).rglob(extension))
    files.extend(workspace.joinpath("analysis").glob("*.py"))
    for relative in ("pytest.ini", "scripts/run_dispatch_grpo_autodl.sh",
            "scripts/export_dispatch_grpo_results.py", "scripts/build_dispatch_grpo_update.py",
            "docs/dispatch_grpo_review_20261028.md", "docs/dispatch_grpo_autodl_20261028_CN.md",
            "delivery/dispatch_grpo_update_20261028/install.py",
            "delivery/full_dispatch_update_20261028/install.py", "delivery/probe_risk_update_20261027/install.py"):
        files.append(workspace / relative)
    for path in files:
        target = payload / path.relative_to(workspace)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    inputs = {
        "artifacts/multinode/full_dispatch_inputs_20261028.pt": workspace / "inputs/full_dispatch_inputs_20261028.pt",
        "artifacts/multinode/dispatch_grpo_init_20261028/binary.pt": source / "policy/binary.pt",
        "artifacts/multinode/dispatch_grpo_init_20261028/warmstart.pt": source / "policy/warmstart.pt",
        "artifacts/multinode/dispatch_grpo_init_20261028/fit_components.pt": source / "fit_components.pt"}
    for relative, path in inputs.items():
        target = payload / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(workspace / "delivery/dispatch_grpo_update_20261028/install.py", package / "install.py")
    manifest = dict(protocol="dispatch_exact_grpo_delivery_v1", no_new_llm_data=True,
        files=[dict(path=p.relative_to(payload).as_posix(), sha256=sha(p)) for p in sorted(payload.rglob("*")) if p.is_file()])
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = output / (name + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                handle.write(path, name + "/" + path.relative_to(package).as_posix())
    result = dict(archive=str(archive), sha256=sha(archive), bytes=archive.stat().st_size,
        files=len(manifest["files"]))
    (output / "release_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    build(args.workspace, args.source, args.out_dir)
