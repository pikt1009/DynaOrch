"""Trace-driven experiment runner backed by a deterministic event simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..contracts import profiles_from_frame
from .metrics import MetricsCalculator
from .simulator import DiscreteEventSimulator


@dataclass
class ExperimentConfig:
    method_name: str
    method_config: Dict[str, Any]
    dataset_name: str
    dataset_path: Path
    workload_scenario: str
    num_requests: int
    model_pool: List[str]
    hardware_profiles: Path
    output_dir: Path
    seed: int = 2026
    enable_cache: bool = True
    max_workers: int = 1
    measurement_mode: str = "profile_driven"
    quality_threshold: float = 0.7


@dataclass
class RequestEvent:
    request_id: str
    arrival_time: float
    prompt: str
    task_type: str
    deadline_ms: float
    priority: float
    ground_truth_model: Optional[str] = None
    ground_truth_quality: Optional[float] = None
    sample: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    method_name: str
    dataset_name: str
    scenario: str
    num_requests: int
    total_duration_sec: float
    outcomes: List[Dict[str, Any]]
    quality_threshold: float
    metrics: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class ExperimentRunner:
    def __init__(
        self,
        config: ExperimentConfig,
        router_factory: Callable,
        evaluator: Optional[Callable[[RequestEvent, str], float]] = None,
    ) -> None:
        self.config = config
        self.router_factory = router_factory
        self.evaluator = evaluator

    def load_workload(self) -> List[RequestEvent]:
        path = self.config.dataset_path
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix in {".jsonl", ".json"}:
            frame = pd.read_json(path, lines=path.suffix == ".jsonl")
        else:
            frame = pd.read_csv(path)
        if "prompt" not in frame:
            raise ValueError("Processed dataset must contain a prompt column")

        trace: list[RequestEvent] = []
        for index, row in frame.head(self.config.num_requests).iterrows():
            if self.config.workload_scenario == "uniform":
                arrival = len(trace) * 1.0
            elif self.config.workload_scenario == "burst":
                arrival = (len(trace) // 10) * 15.0 + (len(trace) % 10) * 0.1
            elif self.config.workload_scenario == "diurnal":
                ordinal = len(trace)
                arrival = ordinal * 0.5 + 5.0 * (1 + np.sin(2 * np.pi * ordinal / 100.0))
            else:
                if "arrival_time" not in row:
                    raise ValueError("Custom workload requires arrival_time")
                arrival = float(row["arrival_time"])
            sample = {key: value for key, value in row.to_dict().items()}
            trace.append(
                RequestEvent(
                    request_id=str(row.get("id", f"req_{len(trace)}")),
                    arrival_time=float(arrival),
                    prompt=str(row["prompt"]),
                    task_type=str(row.get("task_type", "math")),
                    deadline_ms=float(row.get("deadline_ms", 1000.0)),
                    priority=float(row.get("priority", 1.0)),
                    ground_truth_model=row.get("ground_truth_model"),
                    ground_truth_quality=row.get("ground_truth_quality"),
                    sample=sample,
                )
            )
        return sorted(trace, key=lambda event: (event.arrival_time, event.request_id))

    def _load_hardware_profiles(self) -> Dict[str, Dict]:
        if not self.config.hardware_profiles.is_file():
            raise FileNotFoundError(f"Hardware profile not found: {self.config.hardware_profiles}")
        path = self.config.hardware_profiles
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        profiles = profiles_from_frame(frame)
        return {profile.instance_key: profile.model_dump(mode="json") for profile in profiles}

    @staticmethod
    def _route(router: Any, event: RequestEvent, candidates: List[str]) -> str:
        if hasattr(router, "route_event"):
            return router.route_event(event, candidates)
        return router.route(prompt=event.prompt, candidate_models=candidates)

    def execute_request(
        self, event: RequestEvent, router: Any, hardware_profiles: Dict[str, Dict]
    ) -> Dict[str, Any]:
        """Compatibility helper for one routing decision; it does not fabricate quality."""
        try:
            selected = self._route(router, event, self.config.model_pool)
            profile = hardware_profiles.get(selected)
            return {
                "request_id": event.request_id,
                "selected_model": selected,
                "routing_time_ms": 0.0,
                "predicted_latency_ms": profile.get("mean_latency_ms") if profile else None,
                "task_score": None,
                "deadline_met": False,
                "error": None if profile else "missing canonical profile",
            }
        except Exception as exc:
            return {
                "request_id": event.request_id,
                "selected_model": None,
                "routing_time_ms": None,
                "predicted_latency_ms": None,
                "task_score": None,
                "deadline_met": False,
                "error": str(exc),
            }

    def run(self) -> ExperimentResult:
        if self.evaluator is None:
            raise RuntimeError("ExperimentRunner requires a task evaluator; quality cannot be inferred")
        trace = self.load_workload()
        profiles = self._load_hardware_profiles()
        missing = sorted(set(self.config.model_pool).difference(profiles))
        if missing:
            raise ValueError(f"Candidate pool has no canonical profiles: {missing}")
        router = self.router_factory(self.config.method_name, self.config.method_config)
        simulator = DiscreteEventSimulator(profiles, mode=self.config.measurement_mode)
        outcomes = simulator.run(
            trace,
            lambda event: self._route(router, event, self.config.model_pool),
            self.evaluator,
        )
        metrics = MetricsCalculator().compute_primary(outcomes, self.config.quality_threshold)
        errors = [outcome["error"] for outcome in outcomes if outcome.get("error")]
        duration = max((outcome["completion_time"] for outcome in outcomes), default=0.0)
        result = ExperimentResult(
            method_name=self.config.method_name,
            dataset_name=self.config.dataset_name,
            scenario=self.config.workload_scenario,
            num_requests=len(outcomes),
            total_duration_sec=duration,
            outcomes=outcomes,
            quality_threshold=self.config.quality_threshold,
            metrics=metrics,
            errors=errors,
        )
        self._save_outcomes(result)
        return result

    def _save_outcomes(self, result: ExperimentResult) -> Path:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.config.output_dir / f"{result.method_name}_{timestamp}.json"
        path.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
        return path
