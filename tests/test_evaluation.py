"""Tests for evaluation framework."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import json
import tempfile
import shutil

from wmsched_llm.evaluation import (
    ExperimentRunner,
    MetricsCalculator,
    ResultAggregator,
)
from wmsched_llm.evaluation.runner import ExperimentConfig, RequestEvent


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def test_dataset(temp_dir):
    """Create test dataset."""
    df = pd.DataFrame({
        "prompt": [f"Test prompt {i}" for i in range(10)],
        "task_type": ["math"] * 10,
        "deadline_ms": [1000.0] * 10,
        "priority": [1.0] * 10
    })

    dataset_path = temp_dir / "test_dataset.parquet"
    df.to_parquet(dataset_path)

    return dataset_path


@pytest.fixture
def test_outcomes():
    """Create test outcomes."""
    return [
        {
            "request_id": "req1",
            "selected_model": "model_a",
            "routing_time_ms": 10.0,
            "predicted_latency_ms": 100.0,
            "quality_score": 0.85,
            "is_correct": True,
            "deadline_met": True,
            "resource_constraints_met": True,
            "safety_passed": True,
            "priority": 1.0
        },
        {
            "request_id": "req2",
            "selected_model": "model_b",
            "routing_time_ms": 15.0,
            "predicted_latency_ms": 200.0,
            "quality_score": 0.60,
            "is_correct": False,
            "deadline_met": False,
            "resource_constraints_met": True,
            "safety_passed": True,
            "priority": 2.0
        },
        {
            "request_id": "req3",
            "selected_model": "model_a",
            "routing_time_ms": 12.0,
            "predicted_latency_ms": 100.0,
            "quality_score": 0.90,
            "is_correct": True,
            "deadline_met": True,
            "resource_constraints_met": True,
            "safety_passed": True,
            "priority": 1.0
        }
    ]


class TestExperimentRunner:
    """Tests for experiment runner."""

    def test_initialization(self, test_dataset, temp_dir):
        """Test runner initialization."""
        config = ExperimentConfig(
            method_name="test_method",
            method_config={},
            dataset_name="test",
            dataset_path=test_dataset,
            workload_scenario="uniform",
            num_requests=10,
            model_pool=["model_a", "model_b"],
            hardware_profiles=temp_dir / "profiles.parquet",
            output_dir=temp_dir / "outputs",
            max_workers=1
        )

        def router_factory(name, config):
            class DummyRouter:
                def route(self, prompt, candidate_models):
                    return candidate_models[0]
            return DummyRouter()

        runner = ExperimentRunner(config, router_factory)
        assert runner.config.method_name == "test_method"

    def test_load_workload(self, test_dataset, temp_dir):
        """Test workload loading."""
        config = ExperimentConfig(
            method_name="test",
            method_config={},
            dataset_name="test",
            dataset_path=test_dataset,
            workload_scenario="uniform",
            num_requests=5,
            model_pool=["model_a"],
            hardware_profiles=temp_dir / "profiles.parquet",
            output_dir=temp_dir / "outputs"
        )

        def router_factory(name, config):
            class DummyRouter:
                def route(self, prompt, candidate_models):
                    return candidate_models[0]
            return DummyRouter()

        runner = ExperimentRunner(config, router_factory)
        trace = runner.load_workload()

        assert len(trace) == 5
        assert all(isinstance(e, RequestEvent) for e in trace)

    def test_execute_request(self, test_dataset, temp_dir):
        """Test single request execution."""
        config = ExperimentConfig(
            method_name="test",
            method_config={},
            dataset_name="test",
            dataset_path=test_dataset,
            workload_scenario="uniform",
            num_requests=1,
            model_pool=["model_a"],
            hardware_profiles=temp_dir / "profiles.parquet",
            output_dir=temp_dir / "outputs"
        )

        def router_factory(name, config):
            class DummyRouter:
                def route(self, prompt, candidate_models):
                    return candidate_models[0]
            return DummyRouter()

        runner = ExperimentRunner(config, router_factory)

        event = RequestEvent(
            request_id="test",
            arrival_time=0.0,
            prompt="Test prompt",
            task_type="math",
            deadline_ms=1000.0,
            priority=1.0
        )

        router = router_factory("test", {})
        outcome = runner.execute_request(event, router, {})

        assert outcome["request_id"] == "test"
        assert outcome["selected_model"] == "model_a"
        assert "routing_time_ms" in outcome

    def test_runner_prefers_event_aware_router(self):
        event = RequestEvent(
            request_id="r1", arrival_time=0.0, prompt="test", task_type="math",
            deadline_ms=100.0, priority=1.0,
        )

        class EventRouter:
            def route_event(self, received, candidates):
                assert received is event
                return candidates[-1]

        assert ExperimentRunner._route(EventRouter(), event, ["a", "b"]) == "b"


class TestMetricsCalculator:
    """Tests for metrics calculator."""

    def test_initialization(self):
        """Test calculator initialization."""
        calc = MetricsCalculator()
        assert calc.hardware_profiles == {}
        assert calc.cost_model == {}

    def test_compute_quality_metrics(self, test_outcomes):
        """Test quality metrics computation."""
        calc = MetricsCalculator()
        metrics = calc.compute_quality_metrics(test_outcomes)

        assert "quality_mean" in metrics
        assert "quality_std" in metrics
        assert "correctness_rate" in metrics

        assert 0 <= metrics["quality_mean"] <= 1
        assert 0 <= metrics["correctness_rate"] <= 1

    def test_compute_jssr(self, test_outcomes):
        """Test JSSR computation."""
        calc = MetricsCalculator()
        jssr_metrics = calc.compute_jssr(test_outcomes, quality_threshold=0.7)

        assert "jssr" in jssr_metrics
        assert "jssr_by_priority" in jssr_metrics

        assert 0 <= jssr_metrics["jssr"] <= 1

    def test_compute_latency_metrics(self, test_outcomes):
        """Test latency metrics computation."""
        calc = MetricsCalculator()
        latency_metrics = calc.compute_latency_metrics(test_outcomes)

        assert "latency_mean_ms" in latency_metrics
        assert "latency_p95_ms" in latency_metrics
        assert "deadline_met_rate" in latency_metrics

        assert latency_metrics["latency_mean_ms"] > 0
        assert 0 <= latency_metrics["deadline_met_rate"] <= 1

    def test_compute_resource_metrics(self, test_outcomes):
        """Test resource metrics computation."""
        hardware_profiles = {
            "model_a": {"memory_mb": 2000},
            "model_b": {"memory_mb": 4000}
        }

        calc = MetricsCalculator(hardware_profiles=hardware_profiles)
        resource_metrics = calc.compute_resource_metrics(test_outcomes)

        assert "avg_memory_mb" in resource_metrics
        assert "peak_memory_mb" in resource_metrics

    def test_compute_cost_metrics(self, test_outcomes):
        """Test cost metrics computation."""
        cost_model = {
            "model_a": 0.001,
            "model_b": 0.002
        }

        calc = MetricsCalculator(cost_model=cost_model)
        cost_metrics = calc.compute_cost_metrics(test_outcomes)

        assert "total_cost" in cost_metrics
        assert "cost_per_request" in cost_metrics
        assert cost_metrics["total_cost"] > 0

    def test_compute_model_distribution(self, test_outcomes):
        """Test model distribution computation."""
        calc = MetricsCalculator()
        distribution = calc.compute_model_distribution(test_outcomes)

        assert "model_a" in distribution
        assert "model_b" in distribution
        assert distribution["model_a"] == 2
        assert distribution["model_b"] == 1

    def test_compute_all(self, test_outcomes):
        """Test complete metrics computation."""
        hardware_profiles = {
            "model_a": {"memory_mb": 2000},
            "model_b": {"memory_mb": 4000}
        }
        cost_model = {
            "model_a": 0.001,
            "model_b": 0.002
        }

        calc = MetricsCalculator(
            hardware_profiles=hardware_profiles,
            cost_model=cost_model
        )

        summary = calc.compute_all(test_outcomes)

        assert summary.quality_mean > 0
        assert summary.jssr > 0
        assert summary.latency_mean_ms > 0
        assert summary.num_requests == 3
        assert summary.num_errors == 0


class TestResultAggregator:
    """Tests for result aggregator."""

    def test_initialization(self, temp_dir):
        """Test aggregator initialization."""
        aggregator = ResultAggregator(temp_dir)
        assert aggregator.results_dir == temp_dir

    def test_load_results(self, temp_dir, test_outcomes):
        """Test result loading."""
        # Create test result files
        result_data = {
            "method_name": "test_method",
            "dataset_name": "test",
            "scenario": "uniform",
            "outcomes": test_outcomes
        }

        result_file = temp_dir / "result1.json"
        with open(result_file, 'w') as f:
            json.dump(result_data, f)

        aggregator = ResultAggregator(temp_dir)
        num_loaded = aggregator.load_results()

        assert num_loaded == 1
        assert len(aggregator.results) == 1

    def test_aggregate_by_method(self, temp_dir, test_outcomes):
        """Test method-level aggregation."""
        # Create test results
        for i in range(2):
            result_data = {
                "method_name": f"method_{i}",
                "dataset_name": "test",
                "scenario": "uniform",
                "outcomes": test_outcomes
            }

            result_file = temp_dir / f"result_{i}.json"
            with open(result_file, 'w') as f:
                json.dump(result_data, f)

        aggregator = ResultAggregator(temp_dir)
        aggregator.load_results()

        df = aggregator.aggregate_by_method()

        assert not df.empty

    def test_compare_methods(self, temp_dir, test_outcomes):
        """Test method comparison."""
        # Create results for two methods
        for method in ["method_a", "method_b"]:
            result_data = {
                "method_name": method,
                "dataset_name": "test",
                "scenario": "uniform",
                "outcomes": test_outcomes
            }

            result_file = temp_dir / f"{method}.json"
            with open(result_file, 'w') as f:
                json.dump(result_data, f)

        aggregator = ResultAggregator(temp_dir)
        aggregator.load_results()

        comparison = aggregator.compare_methods(
            metric="jssr",
            baseline="method_a"
        )

        assert not comparison.empty

    def test_aggregator_uses_strict_joint_satisfaction(self, temp_dir):
        result_data = {
            "method_name": "strict_method",
            "dataset_name": "test",
            "scenario": "uniform",
            "quality_threshold": 0.7,
            "outcomes": [
                {
                    "task_score": None,
                    "deadline_met": True,
                    "resource_constraints_met": True,
                    "safety_passed": True,
                    "total_latency_ms": 10.0,
                    "error": None,
                }
            ],
        }
        (temp_dir / "strict.json").write_text(json.dumps(result_data), encoding="utf-8")
        aggregator = ResultAggregator(temp_dir)
        aggregator.load_results()

        grouped = aggregator.aggregate_by_method()
        comparison = aggregator.compare_methods(metric="jssr", baseline="strict_method")

        assert grouped.loc["strict_method", ("jssr", "mean")] == 0.0
        assert comparison.iloc[0]["jssr_mean"] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
