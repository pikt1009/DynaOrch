"""Metrics calculation for experiment evaluation.

Computes:
- Quality metrics (correctness, F1, match rate)
- JSSR (Job Satisfaction Success Rate)
- Latency metrics (mean, P95, P99)
- Resource utilization
- Cost metrics
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class MetricsSummary:
    """Summary of computed metrics."""
    # Quality metrics
    quality_mean: float
    quality_std: float
    correctness_rate: float

    # JSSR (Job Satisfaction Success Rate)
    jssr: float
    jssr_by_priority: Dict[str, float]

    # Latency metrics
    latency_mean_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    deadline_met_rate: float

    # Resource metrics
    avg_memory_mb: float
    peak_memory_mb: float
    gpu_utilization: Optional[float]

    # Cost metrics
    total_cost: float
    cost_per_request: float

    # Model selection distribution
    model_distribution: Dict[str, int]

    # Additional stats
    num_requests: int
    num_errors: int


class MetricsCalculator:
    """Calculate evaluation metrics from experiment outcomes."""

    def __init__(
        self,
        hardware_profiles: Optional[Dict[str, Dict]] = None,
        cost_model: Optional[Dict[str, float]] = None
    ):
        """
        Args:
            hardware_profiles: {model: {latency, memory, ...}}
            cost_model: {model: cost_per_request}
        """
        self.hardware_profiles = hardware_profiles or {}
        self.cost_model = cost_model or {}

    def compute_quality_metrics(
        self,
        outcomes: List[Dict]
    ) -> Dict[str, float]:
        """
        Compute quality-related metrics.

        Args:
            outcomes: List of request outcomes

        Returns:
            metrics: Dictionary of quality metrics
        """
        qualities = []
        correct_count = 0
        total_count = 0

        for outcome in outcomes:
            if outcome.get("error"):
                continue

            # Quality score (if available)
            score = outcome.get("task_score", outcome.get("quality_score"))
            if score is not None:
                qualities.append(float(score))

            # Correctness (binary)
            if "is_correct" in outcome:
                total_count += 1
                if outcome["is_correct"]:
                    correct_count += 1

        metrics = {
            "quality_mean": np.mean(qualities) if qualities else 0.0,
            "quality_std": np.std(qualities) if qualities else 0.0,
            "quality_min": np.min(qualities) if qualities else 0.0,
            "quality_max": np.max(qualities) if qualities else 0.0,
            "correctness_rate": correct_count / total_count if total_count > 0 else 0.0,
            "num_evaluated": len(qualities)
        }

        return metrics

    def compute_jssr(
        self,
        outcomes: List[Dict],
        quality_threshold: float = 0.7,
        latency_factor: float = 1.0
    ) -> Dict[str, float]:
        """
        Compute JSSR (Job Satisfaction Success Rate).

        JSSR = fraction of requests where:
        - Quality >= threshold
        - Latency <= deadline
        - No errors

        Args:
            outcomes: List of request outcomes
            quality_threshold: Minimum acceptable quality
            latency_factor: Scaling factor for latency constraint

        Returns:
            jssr_metrics: JSSR overall and by priority
        """
        satisfied_count = 0
        total_count = 0

        # By priority
        priority_counts = {}
        priority_satisfied = {}

        for outcome in outcomes:
            total_count += 1

            quality = outcome.get("task_score", outcome.get("quality_score"))
            quality_ok = quality is not None and quality >= quality_threshold

            # Check latency
            deadline_met = bool(outcome.get("deadline_met", False))
            resource_ok = bool(outcome.get("resource_constraints_met", False))
            safety_ok = bool(outcome.get("safety_passed", False))

            is_satisfied = (
                not outcome.get("error") and quality_ok and deadline_met and resource_ok and safety_ok
            )

            if is_satisfied:
                satisfied_count += 1

            # Track by priority
            priority = outcome.get("priority", "default")
            priority_str = f"p{int(priority)}" if isinstance(priority, (int, float)) else str(priority)

            if priority_str not in priority_counts:
                priority_counts[priority_str] = 0
                priority_satisfied[priority_str] = 0

            priority_counts[priority_str] += 1
            if is_satisfied:
                priority_satisfied[priority_str] += 1

        # Compute JSSR
        jssr = satisfied_count / total_count if total_count > 0 else 0.0

        jssr_by_priority = {
            p: priority_satisfied[p] / priority_counts[p] if priority_counts[p] > 0 else 0.0
            for p in priority_counts
        }

        return {
            "jssr": jssr,
            "jssr_by_priority": jssr_by_priority,
            "satisfied_count": satisfied_count,
            "total_count": total_count
        }

    def compute_latency_metrics(
        self,
        outcomes: List[Dict]
    ) -> Dict[str, float]:
        """
        Compute latency metrics.

        Args:
            outcomes: List of request outcomes

        Returns:
            latency_metrics: Mean, P95, P99, deadline met rate
        """
        latencies = []
        deadline_met_count = 0
        total_count = 0

        for outcome in outcomes:
            if outcome.get("error"):
                continue

            # Total latency = routing + inference
            if "total_latency_ms" in outcome:
                total_latency = float(outcome["total_latency_ms"])
            else:
                routing_time = outcome.get("routing_time_ms", 0.0)
                inference_time = outcome.get("predicted_latency_ms", 0.0)
                total_latency = routing_time + inference_time
            if not np.isfinite(total_latency):
                raise ValueError("Outcome contains non-finite latency")

            latencies.append(total_latency)

            # Check deadline
            total_count += 1
            if outcome.get("deadline_met", False):
                deadline_met_count += 1

        if not latencies:
            return {
                "latency_mean_ms": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "latency_p99_ms": 0.0,
                "deadline_met_rate": 0.0
            }

        return {
            "latency_mean_ms": np.mean(latencies),
            "latency_p50_ms": np.percentile(latencies, 50),
            "latency_p95_ms": np.percentile(latencies, 95),
            "latency_p99_ms": np.percentile(latencies, 99),
            "deadline_met_rate": deadline_met_count / total_count if total_count > 0 else 0.0,
            "num_measured": len(latencies)
        }

    def compute_primary(self, outcomes: List[Dict], quality_threshold: float) -> Dict[str, float]:
        """Return the three paper metrics after strict mode and finiteness checks."""
        modes = {outcome.get("measurement_mode") for outcome in outcomes if outcome.get("measurement_mode")}
        if len(modes) > 1:
            raise ValueError("Cannot aggregate mixed measurement modes")
        scores = []
        for outcome in outcomes:
            score = outcome.get("task_score", outcome.get("quality_score"))
            if score is not None:
                score = float(score)
                if not np.isfinite(score):
                    raise ValueError("Outcome contains non-finite task score")
                scores.append(score)
        latency = self.compute_latency_metrics(outcomes)
        joint = self.compute_jssr(outcomes, quality_threshold)
        return {
            "task_quality": float(np.mean(scores)) if scores else 0.0,
            "joint_satisfaction_success_rate": float(joint["jssr"]),
            "p95_end_to_end_latency_ms": float(latency["latency_p95_ms"]),
        }

    def compute_resource_metrics(
        self,
        outcomes: List[Dict]
    ) -> Dict[str, float]:
        """
        Compute resource utilization metrics.

        Args:
            outcomes: List of request outcomes

        Returns:
            resource_metrics: Memory, GPU utilization
        """
        memory_usage = []

        for outcome in outcomes:
            if outcome.get("error"):
                continue

            selected_model = outcome.get("selected_model")
            if selected_model and selected_model in self.hardware_profiles:
                memory = self.hardware_profiles[selected_model].get("memory_mb", 0)
                memory_usage.append(memory)

        if not memory_usage:
            return {
                "avg_memory_mb": 0.0,
                "peak_memory_mb": 0.0,
                "gpu_utilization": None
            }

        return {
            "avg_memory_mb": np.mean(memory_usage),
            "peak_memory_mb": np.max(memory_usage),
            "total_memory_gb": np.sum(memory_usage) / 1024.0,
            "gpu_utilization": None
        }

    def compute_cost_metrics(
        self,
        outcomes: List[Dict]
    ) -> Dict[str, float]:
        """
        Compute cost metrics.

        Args:
            outcomes: List of request outcomes

        Returns:
            cost_metrics: Total cost, cost per request
        """
        total_cost = 0.0
        num_requests = 0

        for outcome in outcomes:
            if outcome.get("error"):
                continue

            selected_model = outcome.get("selected_model")
            if selected_model and selected_model in self.cost_model:
                cost = self.cost_model[selected_model]
                total_cost += cost

            num_requests += 1

        return {
            "total_cost": total_cost,
            "cost_per_request": total_cost / num_requests if num_requests > 0 else 0.0,
            "num_requests": num_requests
        }

    def compute_model_distribution(
        self,
        outcomes: List[Dict]
    ) -> Dict[str, int]:
        """
        Compute model selection distribution.

        Args:
            outcomes: List of request outcomes

        Returns:
            distribution: {model: count}
        """
        distribution = {}

        for outcome in outcomes:
            if outcome.get("error"):
                continue

            model = outcome.get("selected_model", "unknown")
            distribution[model] = distribution.get(model, 0) + 1

        return distribution

    def compute_all(
        self,
        outcomes: List[Dict],
        quality_threshold: float = 0.7
    ) -> MetricsSummary:
        """
        Compute all metrics.

        Args:
            outcomes: List of request outcomes
            quality_threshold: Threshold for JSSR

        Returns:
            summary: Complete metrics summary
        """
        print(f"[Metrics] Computing metrics for {len(outcomes)} outcomes...")

        quality = self.compute_quality_metrics(outcomes)
        jssr = self.compute_jssr(outcomes, quality_threshold)
        latency = self.compute_latency_metrics(outcomes)
        resources = self.compute_resource_metrics(outcomes)
        cost = self.compute_cost_metrics(outcomes)
        distribution = self.compute_model_distribution(outcomes)

        # Count errors
        num_errors = sum(1 for o in outcomes if o.get("error"))

        summary = MetricsSummary(
            quality_mean=quality["quality_mean"],
            quality_std=quality["quality_std"],
            correctness_rate=quality["correctness_rate"],
            jssr=jssr["jssr"],
            jssr_by_priority=jssr["jssr_by_priority"],
            latency_mean_ms=latency["latency_mean_ms"],
            latency_p95_ms=latency["latency_p95_ms"],
            latency_p99_ms=latency["latency_p99_ms"],
            deadline_met_rate=latency["deadline_met_rate"],
            avg_memory_mb=resources["avg_memory_mb"],
            peak_memory_mb=resources["peak_memory_mb"],
            gpu_utilization=resources["gpu_utilization"],
            total_cost=cost["total_cost"],
            cost_per_request=cost["cost_per_request"],
            model_distribution=distribution,
            num_requests=len(outcomes) - num_errors,
            num_errors=num_errors
        )

        print(f"[Metrics] Completed:")
        print(f"  JSSR: {summary.jssr:.3f}")
        print(f"  Quality: {summary.quality_mean:.3f} ± {summary.quality_std:.3f}")
        print(f"  Latency P95: {summary.latency_p95_ms:.1f}ms")
        print(f"  Cost/req: {summary.cost_per_request:.4f}")

        return summary
