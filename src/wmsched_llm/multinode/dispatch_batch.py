"""Locked multi-seed dispatch training, cold checks and historical CHECK audit."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from .alignment import file_hash


METHODS = ("exact", "legacy")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def validate_seeds(seeds):
    seeds = list(seeds)
    if (not seeds or len(seeds) != len(set(seeds)) or
            any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("Nonempty unique optimization seeds in uint32 range required")
    return seeds


def open_plan(output, expected, *, resume):
    output = Path(output)
    if output.exists():
        if not resume:
            raise FileExistsError("Batch directory exists; use --resume for this exact plan")
        path = output / "plan.json"
        if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError("Batch protocol/input/source drift; do not mix experiments")
    else:
        output.mkdir(parents=True)
        write_json(output / "plan.json", expected)


@contextmanager
def batch_lock(output):
    path = Path(output) / ".batch.lock"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname()), handle)
        yield
    finally:
        path.unlink()


def snapshot(root, paths):
    root = Path(root).resolve()
    result = {}
    for path in paths:
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Artifact path escapes batch directory")
        result[path.relative_to(root).as_posix()] = file_hash(path)
    return result


def verify_snapshot(root, files):
    root = Path(root).resolve()
    if not files:
        raise ValueError("Empty completed-stage artifact snapshot")
    for name, expected in files.items():
        relative = PurePosixPath(name)
        path = (root / name).resolve()
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name or not path.is_relative_to(root):
            raise ValueError("Unsafe completed artifact path")
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError("Completed artifact drift: " + name)


def resolve_child(root, name):
    root = Path(root).resolve()
    child = (root / name).resolve()
    if not child.is_relative_to(root) or child == root:
        raise ValueError("Unsafe job artifact path")
    return child


def new_stage(directory, stem):
    candidate = directory / stem
    number = 1
    while candidate.exists():
        candidate = directory / f"{stem}_retry_{number:03d}"
        number += 1
    return candidate


def execute_command(command, log_path):
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    with Path(log_path).open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise


def make_plan(args):
    seeds = validate_seeds(args.seeds)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    package = Path(__file__).resolve().parents[1]
    return dict(protocol="dispatch_multiseed_fixed_v1", seeds=seeds, methods=list(METHODS),
        device=args.device, partition_seed=config["seed"],
        bindings={name: file_hash(getattr(args, name)) for name in ("inputs", "components", "warmstart", "config")},
        binary_sha256=file_hash(Path(args.warmstart).with_name("binary.pt")),
        source_sha256={path.relative_to(package.parent).as_posix(): file_hash(path)
            for path in sorted(package.rglob("*.py"))},
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        phases="all FIT and cold-FIT completed before any historical CHECK", scope="historical_internal_check",
        reserved_scored=False, external_scored=False, pilot_seeds_not_pooled=True)


def commands(args, method, seed, run_dir):
    common = ["--root", str(args.root), "--inputs", str(args.inputs),
        "--components", str(args.components), "--warmstart", str(args.warmstart), "--device", args.device]
    training = [sys.executable, "-u", "-m", "wmsched_llm.multinode.dispatch_grpo_experiment",
        *common, "--config", str(args.config), "--method", method, "--training-seed", str(seed)]
    return dict(fit=[*training, "--out-dir", str(run_dir)],
        cold=[*training, "--evaluate-only", "--checkpoint", str(run_dir / "best.pt"),
            "--out-dir", str(run_dir / "frozen_fit")],
        check=[sys.executable, "-u", "-m", "wmsched_llm.multinode.dispatch_evaluate", *common,
            "--checkpoint", str(run_dir / "best.pt"), "--out-dir", str(run_dir / "check")])


def run(args, *, execute=None):
    from .dispatch_report import summarize, write_report
    execute = execute_command if execute is None else execute
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no paid-run CPU fallback")
    began = time.perf_counter()
    plan = make_plan(args)
    output = Path(args.out_dir).resolve()
    open_plan(output, plan, resume=args.resume)
    state_path = output / "jobs.json"
    with batch_lock(output):
        jobs = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        for job in jobs.values():
            for stage in ("fit", "cold", "check"):
                if stage in job:
                    verify_snapshot(output, job[stage])
        probe = commands(args, "exact", plan["seeds"][0], output / "unused")["fit"][:-2]
        if execute([*probe, "--preflight-only"], output / "preflight.log") != 0:
            raise RuntimeError("Preflight failed; no training launched")
        expected_jobs = {f"{method}_seed{seed}" for method in METHODS for seed in plan["seeds"]}
        summary_path = output / "summary.json"
        if summary_path.is_file() and set(jobs) == expected_jobs and all(
                all(stage in job for stage in ("fit", "cold", "check")) for job in jobs.values()):
            completed = json.loads(summary_path.read_text(encoding="utf-8"))
            if (completed.get("complete") and completed.get("seeds") == plan["seeds"] and
                    completed.get("methods") == list(METHODS) and
                    len(completed.get("records", [])) == len(expected_jobs) and
                    (output / "summary.csv").is_file() and (output / "aggregates.csv").is_file()):
                print(f"Already complete: {summary_path}", flush=True)
                return completed

        def validate_fit(method, seed, directory):
            report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            if (report["method"] != method or report["training_seed"] != seed or
                    report["partition_seed"] != plan["partition_seed"] or
                    any(report[name + "_sha256"] != plan["bindings"][name]
                        for name in ("inputs", "components", "warmstart", "config")) or
                    report["training"].get("training_seed") != seed or
                    not report["training"]["frozen_match"]):
                raise ValueError("FIT report does not match planned method/seed/bindings")
            return report

        try:
            for method in METHODS:
                for seed in plan["seeds"]:
                    key = f"{method}_seed{seed}"
                    job = jobs.setdefault(key, dict(method=method, training_seed=seed))
                    if "fit" not in job:
                        parent = output / "jobs" / key
                        parent.mkdir(parents=True, exist_ok=True)
                        count = len(list(parent.glob("attempt_*"))) + 1
                        directory = parent / f"attempt_{count:03d}"
                        job["run_dir"] = directory.relative_to(output).as_posix()
                        write_json(state_path, jobs)
                        print(f"Starting FIT {key}; log={output / (key + '_fit.log')}", flush=True)
                        code = execute(commands(args, method, seed, directory)["fit"], output / (key + "_fit.log"))
                        if code != 0:
                            raise RuntimeError(f"FIT failed: {key}; resume this batch after fixing environment")
                        validate_fit(method, seed, directory)
                        job["fit"] = snapshot(output, [directory / name for name in
                            ("summary.json", "training_report.json", "best.pt", "warmstart.pt", "selected_fit.parquet", "warmstart_fit.parquet")])
                        write_json(state_path, jobs)
                    directory = resolve_child(output, job["run_dir"])
                    validate_fit(method, seed, directory)
                    if "cold" not in job:
                        cold_dir = new_stage(directory, "frozen_fit")
                        job["cold_dir"] = cold_dir.relative_to(directory).as_posix()
                        write_json(state_path, jobs)
                        command = commands(args, method, seed, directory)["cold"]
                        command[-1] = str(cold_dir)
                        if execute(command, output / (key + "_cold.log")) != 0:
                            raise RuntimeError("Cold FIT recheck failed: " + key)
                        cold = json.loads((cold_dir / "summary.json").read_text(encoding="utf-8"))
                        fitted = validate_fit(method, seed, directory)
                        if (not cold["frozen_match"] or cold["weights_updated"] or
                                cold["metrics"] != fitted["training"]["final"] or
                                cold["checkpoint_sha256"] != file_hash(directory / "best.pt")):
                            raise ValueError("Cold FIT report mismatch: " + key)
                        job["cold"] = snapshot(output, [p for p in cold_dir.glob("*") if p.is_file()])
                        write_json(state_path, jobs)
            print("All planned FIT jobs and cold checks complete; starting frozen historical CHECK", flush=True)
            records = []
            reference_traces = None
            for method in METHODS:
                for seed in plan["seeds"]:
                    key = f"{method}_seed{seed}"
                    job = jobs[key]
                    directory = resolve_child(output, job["run_dir"])
                    if "check" not in job:
                        check_dir = new_stage(directory, "check")
                        job["check_dir"] = check_dir.relative_to(directory).as_posix()
                        write_json(state_path, jobs)
                        print(f"Frozen CHECK {key}", flush=True)
                        command = commands(args, method, seed, directory)["check"]
                        command[-1] = str(check_dir)
                        if execute(command, output / (key + "_check.log")) != 0:
                            raise RuntimeError("Frozen CHECK failed: " + key)
                        report = json.loads((check_dir / "summary.json").read_text(encoding="utf-8"))
                        if (report["training_seed"] != seed or report["weights_updated"] or not report["frozen_match"] or
                                report["checkpoint_sha256"] != file_hash(directory / "best.pt") or
                                report["external_scored"] or report["reserved_scored"]):
                            raise ValueError("Frozen CHECK report mismatch: " + key)
                        job["check"] = snapshot(output, [p for p in check_dir.glob("*") if p.is_file()])
                        write_json(state_path, jobs)
                    check_dir = resolve_child(directory, job["check_dir"])
                    check = json.loads((check_dir / "summary.json").read_text(encoding="utf-8"))
                    references = {name: check["service_trace_sha256"][name] for name in ("warmstart", "quality_first")}
                    if reference_traces is not None and references != reference_traces:
                        raise ValueError("Frozen reference service traces differ across methods/seeds")
                    reference_traces = references
                    fit_report = validate_fit(method, seed, directory)["training"]
                    from .probe_risk_transfer_run import annotate, describe
                    fit_report["metrics"] = {name: describe(annotate(pd.read_parquet(directory / path).to_dict("records")))
                        for name, path in (("start", "warmstart_fit.parquet"), ("final", "selected_fit.parquet"))}
                    records.append(dict(method=method, training_seed=seed, run_dir=job["run_dir"],
                        fit=fit_report, check=check))
            if make_plan(args) != plan:
                raise ValueError("Input or source drift during batch")
            report = summarize(records, plan["seeds"])
            report.update(records=records, protocol=plan["protocol"], elapsed_s=time.perf_counter() - began,
                external_scored=False, reserved_scored=False, paper_qualified=False,
                previous_failure_recorded=(output / "failure.json").exists())
            write_report(report, output)
            if not report["complete"]:
                raise ValueError("Incomplete batch report; missing task/stage entries are not success")
            print(f"Complete: {output / 'summary.json'}", flush=True)
            return report
        except BaseException as exc:
            write_json(output / "failure.json", dict(error=str(exc), complete=False,
                elapsed_s=time.perf_counter() - began, resume_directory=str(output)))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    for name in ("inputs", "components", "warmstart", "config", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
