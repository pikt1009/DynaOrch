"""Archive a complete multi-seed run for independent review."""
import argparse
import json
from pathlib import Path
import zipfile


def export(run_dir):
    root = Path(run_dir).resolve()
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    jobs = json.loads((root / "jobs.json").read_text(encoding="utf-8"))
    if not report["complete"] or len(report["records"]) != len(report["seeds"]) * 2:
        raise ValueError("Cannot archive an incomplete multi-seed run")
    names = ["plan.json", "jobs.json", "summary.json", "summary.csv", "aggregates.csv"]
    for record in report["records"]:
        run = (root / record["run_dir"]).resolve()
        if not run.is_relative_to(root):
            raise ValueError("Unsafe job directory")
        names.extend((run / name).relative_to(root).as_posix() for name in (
            "summary.json", "training_report.json", "progress.json", "best.pt",
            "selected_fit.parquet", "warmstart_fit.parquet"))
        job = jobs[f"{record['method']}_seed{record['training_seed']}"]
        cold_dir = (run / job["cold_dir"]).resolve()
        if not cold_dir.is_relative_to(run):
            raise ValueError("Unsafe frozen FIT directory")
        names.extend((cold_dir / name).relative_to(root).as_posix() for name in (
            "summary.json", "frozen_fit.parquet"))
        check_dir = (run / job["check_dir"]).resolve()
        if not check_dir.is_relative_to(run):
            raise ValueError("Unsafe frozen CHECK directory")
        names.extend((check_dir / name).relative_to(root).as_posix() for name in (
            "summary.json", "policy.parquet", "warmstart.parquet", "quality_first.parquet"))
    archive = root.parent / (root.name + "_diagnostic.zip")
    if archive.exists():
        with zipfile.ZipFile(archive) as existing:
            expected = {root.name + "/" + name for name in names}
            if (set(existing.namelist()) != expected or existing.testzip() is not None or
                    any(existing.read(root.name + "/" + name) != (root / name).read_bytes()
                        for name in names)):
                raise ValueError("Existing diagnostic archive differs from completed run")
        print("Diagnostic archive:", archive, flush=True)
        return archive
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as output:
        for name in names:
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Missing or unsafe run artifact: " + name)
            output.write(path, root.name + "/" + name)
    print("Diagnostic archive:", archive, flush=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    export(parser.parse_args().run_dir)
