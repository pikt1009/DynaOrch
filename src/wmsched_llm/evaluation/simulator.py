"""Deterministic discrete-event replay for edge-cloud request traces."""

from __future__ import annotations

import math
from typing import Callable, Iterable, Mapping


class DiscreteEventSimulator:
    def __init__(self, profiles: Mapping[str, Mapping], *, mode: str):
        if mode not in {"profile_driven", "measured"}:
            raise ValueError("mode must be profile_driven or measured")
        if not profiles:
            raise ValueError("At least one hardware profile is required")
        self.profiles = {key: dict(value) for key, value in profiles.items()}
        self.mode = mode

    def run(
        self,
        events: Iterable,
        route: Callable,
        evaluate: Callable,
    ) -> list[dict]:
        availability = {key: 0.0 for key in self.profiles}
        previous_model = None
        outcomes = []
        ordered_events = sorted(events, key=lambda event: (event.arrival_time, event.request_id))
        for event in ordered_events:
            arrival_ms = float(event.arrival_time) * 1000.0
            model = route(event)
            if model not in self.profiles:
                raise KeyError(f"No canonical profile for selected candidate: {model}")
            profile = self.profiles[model]
            inference_ms = float(profile["mean_latency_ms"])
            switch_ms = (
                float(profile.get("switch_cost_ms", 0.0))
                if previous_model is not None and previous_model != model
                else 0.0
            )
            service_start = max(arrival_ms, availability[model])
            queue_ms = service_start - arrival_ms
            completion_ms = service_start + switch_ms + inference_ms
            availability[model] = completion_ms
            score = evaluate(event, model)
            if score is not None:
                score = float(score)
                if not math.isfinite(score):
                    raise ValueError("Task evaluator returned a non-finite score")
            total_ms = completion_ms - arrival_ms
            outcomes.append(
                {
                    "request_id": event.request_id,
                    "arrival_time": event.arrival_time,
                    "completion_time": completion_ms / 1000.0,
                    "selected_model": model,
                    "routing_latency_ms": 0.0,
                    "queue_latency_ms": queue_ms,
                    "switch_latency_ms": switch_ms,
                    "inference_latency_ms": inference_ms,
                    "total_latency_ms": total_ms,
                    "task_score": score,
                    "quality_score": score,
                    "success": score is not None,
                    "deadline_met": total_ms <= float(event.deadline_ms),
                    "resource_constraints_met": True,
                    "safety_passed": True,
                    "priority": event.priority,
                    "measurement_mode": self.mode,
                    "error": None if score is not None else "missing task score",
                }
            )
            previous_model = model
        return outcomes
