import subprocess
import sys


def test_experiment_cli_help():
    result = subprocess.run(
        [sys.executable, "scripts/run_experiment.py", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "--config" in result.stdout


def test_smoke_cli_help():
    result = subprocess.run(
        [sys.executable, "scripts/run_smoke.py", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "--validate-only" in result.stdout
    assert "--max-samples" in result.stdout
