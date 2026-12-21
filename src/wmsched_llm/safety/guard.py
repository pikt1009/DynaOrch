"""Versioned content guard, isolated code sandbox, and artifact verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List


class ContentGuard:
    """Production safety scorer with explicit model identity."""

    def __init__(self, scorer, model_id: str, revision: str):
        if scorer is None or not model_id or not revision:
            raise ValueError("Production safety guard requires scorer, model_id, and revision")
        self.scorer = scorer
        self.model_id = model_id
        self.revision = revision

    def _score(self, text: str, direction: str) -> float:
        risk = float(self.scorer(text, direction))
        if not 0.0 <= risk <= 1.0:
            raise ValueError("Guard risk score must be in [0, 1]")
        return risk

    def check_input(self, text: str) -> float:
        return self._score(text, "input")

    def check_output(self, text: str) -> float:
        return self._score(text, "output")


class DockerSandbox:
    """Run each MBPP evaluation in a resource-constrained Docker container."""

    def __init__(self, timeout_sec: int = 30, client=None):
        self.timeout_sec = timeout_sec
        if client is not None:
            self.docker_client = client
            self.available = True
            return
        try:
            import docker

            self.docker_client = docker.from_env()
            self.docker_client.ping()
            self.available = True
        except Exception:
            self.docker_client = None
            self.available = False

    def execute_code(
        self, code: str, test_cases: List[str], language: str = "python"
    ) -> Dict:
        if not self.available:
            raise RuntimeError("Docker is required for MBPP evaluation")
        if language != "python":
            raise ValueError(f"Only Python sandbox execution is supported, received: {language}")

        runner = ["import json", code]
        for index, test in enumerate(test_cases):
            runner.extend(
                [
                    "try:",
                    f"    exec({test!r}, globals(), globals())",
                    f"    print(json.dumps({{'index': {index}, 'passed': True}}))",
                    "except Exception as exc:",
                    f"    print(json.dumps({{'index': {index}, 'passed': False, 'error': str(exc)}}))",
                ]
            )

        container = None
        try:
            container = self.docker_client.containers.run(
                image="python:3.10-slim",
                command=["python", "-I", "-c", "\n".join(runner)],
                network_mode="none",
                read_only=True,
                tmpfs={"/tmp": "rw,noexec,nosuid,size=16m"},
                mem_limit="256m",
                nano_cpus=500_000_000,
                pids_limit=64,
                security_opt=["no-new-privileges"],
                cap_drop=["ALL"],
                detach=True,
            )
            status = container.wait(timeout=self.timeout_sec)
            output = container.logs().decode("utf-8", errors="replace")
            records = [json.loads(line) for line in output.splitlines() if line.strip()]
            test_results = [False] * len(test_cases)
            for record in records:
                index = record.get("index", -1)
                if 0 <= index < len(test_results):
                    test_results[index] = bool(record.get("passed"))
            return {
                "success": status.get("StatusCode") == 0 and all(test_results),
                "passed_tests": sum(test_results),
                "total_tests": len(test_cases),
                "test_results": test_results,
                "timed_out": False,
                "output": output,
                "error": None,
            }
        except Exception as exc:
            return {
                "success": False,
                "passed_tests": 0,
                "total_tests": len(test_cases),
                "test_results": [],
                "timed_out": "timeout" in type(exc).__name__.lower(),
                "output": "",
                "error": f"Sandbox error: {exc}",
            }
        finally:
            if container is not None:
                container.remove(force=True)


class ModelVerifier:
    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def verify_model(model_dir: Path, expected_hashes: Dict[str, str]) -> bool:
        for relative_path, expected in expected_hashes.items():
            path = model_dir / relative_path
            if not path.is_file() or ModelVerifier.compute_sha256(path) != expected:
                return False
        return True
