import pytest

from wmsched_llm.evaluation.metrics import MetricsCalculator


def test_missing_quality_can_never_satisfy_joint_constraints():
    outcomes = [{"success": True, "deadline_met": True, "resource_constraints_met": True,
                 "safety_passed": True, "total_latency_ms": 1.0, "error": None}]
    assert MetricsCalculator().compute_jssr(outcomes, quality_threshold=0.5)["jssr"] == 0.0


def test_missing_resource_or_safety_evidence_cannot_satisfy_joint_constraints():
    outcomes = [{"task_score": 1.0, "deadline_met": True, "total_latency_ms": 1.0,
                 "error": None}]
    assert MetricsCalculator().compute_jssr(outcomes, quality_threshold=0.5)["jssr"] == 0.0


def test_primary_metrics_reject_nonfinite_latency():
    outcomes = [{"task_score": 1.0, "success": True, "deadline_met": True,
                 "resource_constraints_met": True, "safety_passed": True,
                 "total_latency_ms": float("nan"), "error": None}]
    with pytest.raises(ValueError, match="non-finite"):
        MetricsCalculator().compute_primary(outcomes, quality_threshold=0.5)


def test_mixed_measurement_modes_are_rejected():
    outcomes = [
        {"task_score": 1.0, "total_latency_ms": 1.0, "measurement_mode": "measured"},
        {"task_score": 1.0, "total_latency_ms": 1.0, "measurement_mode": "profile_driven"},
    ]
    with pytest.raises(ValueError, match="measurement modes"):
        MetricsCalculator().compute_primary(outcomes, quality_threshold=0.5)
