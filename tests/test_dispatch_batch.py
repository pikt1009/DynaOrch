import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_batch_plan_rejects_duplicate_seeds_and_does_not_treat_missing_jobs_as_success(tmp_path):
    from wmsched_llm.multinode.dispatch_batch import validate_seeds, open_plan
    for seeds in ([], [2026, 2026], [-1], [True]):
        with pytest.raises(ValueError):
            validate_seeds(seeds)
    assert validate_seeds([2026, 2027, 2028]) == [2026, 2027, 2028]
    output = tmp_path / "batch"
    open_plan(output, {"protocol": "first"}, resume=False)
    with pytest.raises(FileExistsError):
        open_plan(output, {"protocol": "first"}, resume=False)
    with pytest.raises(ValueError, match="drift"):
        open_plan(output, {"protocol": "other"}, resume=True)


def test_resume_snapshot_rejects_changed_or_outside_files(tmp_path):
    from wmsched_llm.multinode.dispatch_batch import snapshot, verify_snapshot
    path = tmp_path / "weights.pt"
    path.write_bytes(b"original")
    saved = snapshot(tmp_path, [path])
    verify_snapshot(tmp_path, saved)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="drift"):
        verify_snapshot(tmp_path, saved)
    with pytest.raises(ValueError, match="path"):
        verify_snapshot(tmp_path, {"../outside": "ignored"})


def test_batch_lock_blocks_concurrent_run_and_releases_on_error(tmp_path):
    from wmsched_llm.multinode.dispatch_batch import batch_lock
    with pytest.raises(RuntimeError, match="test"):
        with batch_lock(tmp_path):
            with pytest.raises(FileExistsError):
                with batch_lock(tmp_path):
                    pass
            raise RuntimeError("test")
    assert not (tmp_path / ".batch.lock").exists()


def test_real_fixture_batch_finishes_all_fit_before_check_and_resume_runs_no_training(tmp_path, monkeypatch):
    from tests.test_dispatch_multiseed import fixture_context
    from wmsched_llm.multinode import dispatch_batch, dispatch_grpo_experiment, dispatch_evaluate
    import yaml
    args, config, saved = fixture_context(tmp_path, monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    args.config, args.out_dir = str(config_path), str(tmp_path / "suite")
    args.seeds, args.resume = [2026, 2027], False
    calls = []
    crash_once = [True]
    def execute(command, log_path):
        module = command[command.index("-m") + 1]
        tokens = command[command.index("-m") + 2:]
        values = {}
        i = 0
        while i < len(tokens):
            name = tokens[i][2:].replace("-", "_")
            if name in ("evaluate_only", "preflight_only"):
                values[name] = True
                i += 1
            else:
                values[name] = tokens[i+1]
                i += 2
        if "training_seed" in values:
            values["training_seed"] = int(values["training_seed"])
        parsed = SimpleNamespace(evaluate_only=False, preflight_only=False,
            checkpoint=None, **{k:v for k,v in values.items() if k not in ("evaluate_only","preflight_only","checkpoint")})
        for key in ("evaluate_only", "preflight_only", "checkpoint"):
            if key in values: setattr(parsed, key, values[key])
        calls.append((module, parsed.evaluate_only, parsed.preflight_only))
        if parsed.evaluate_only and crash_once[0]:
            crash_once[0] = False
            Path(parsed.out_dir).mkdir()
            raise RuntimeError("simulated cold interruption")
        if module.endswith("dispatch_evaluate"):
            dispatch_evaluate.run(parsed)
        else:
            dispatch_grpo_experiment.run(parsed)
        Path(log_path).write_text("fixture transport; real train/evaluation executed")
        return 0
    with pytest.raises(RuntimeError, match="simulated cold"):
        dispatch_batch.run(args, execute=execute)
    args.resume = True
    report = dispatch_batch.run(args, execute=execute)
    assert report["complete"]
    assert len(report["records"]) == 4
    from scripts.export_dispatch_multiseed_results import export
    import zipfile
    archive = export(args.out_dir)
    assert export(args.out_dir) == archive
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        assert len([name for name in names if name.endswith("/check/summary.json")]) == 4
        assert len([name for name in names if "/frozen_fit" in name and name.endswith("/summary.json")]) == 4
    first_check = next(i for i,c in enumerate(calls) if c[0].endswith("dispatch_evaluate"))
    assert sum(not ev and not pre for module,ev,pre in calls[:first_check]) == 4
    before = len(calls)
    summary_bytes = Path(args.out_dir, "summary.json").read_bytes()
    args.resume = True
    again = dispatch_batch.run(args, execute=execute)
    assert again["complete"] and len(calls) == before + 1  # preflight only
    assert Path(args.out_dir, "summary.json").read_bytes() == summary_bytes
    job = Path(args.out_dir) / again["records"][0]["run_dir"] / "best.pt"
    job.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="drift"):
        dispatch_batch.run(args, execute=execute)
