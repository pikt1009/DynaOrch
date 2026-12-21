"""Tests for baseline routing methods."""

import pytest
import torch
import numpy as np
from pathlib import Path

from wmsched_llm.baselines import (
    RouteLLMRouter,
    IRTRouter,
    MixLLMRouter,
    BESTRouter,
    CascadeRouter,
    HeteroMILPRouter
)


@pytest.fixture
def model_pool():
    """Standard model pool for testing."""
    return [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B"
    ]


@pytest.fixture
def test_prompt():
    """Standard test prompt."""
    return "What is 15 multiplied by 24?"


class TestRouteLLMRouter:
    """Tests for RouteLLM baseline."""

    def test_initialization(self, model_pool):
        """Test router initialization."""
        router = RouteLLMRouter(model_pool=model_pool, device="cpu")
        assert router.model_pool == model_pool
        assert router.device == "cpu"

    def test_embed_prompt(self, model_pool, test_prompt):
        """Test prompt embedding."""
        router = RouteLLMRouter(model_pool=model_pool, device="cpu")
        embedding = router.embed_prompt(test_prompt)

        assert isinstance(embedding, torch.Tensor)
        assert embedding.shape[0] == 1
        assert embedding.shape[1] > 0

    def test_route(self, model_pool, test_prompt):
        """Test routing decision."""
        router = RouteLLMRouter(model_pool=model_pool, device="cpu")
        selected = router.route(test_prompt)

        assert selected in model_pool

    def test_route_with_candidates(self, model_pool, test_prompt):
        """Test routing with candidate subset."""
        router = RouteLLMRouter(model_pool=model_pool, device="cpu")
        candidates = model_pool[:2]
        selected = router.route(test_prompt, candidate_models=candidates)

        assert selected in candidates

    def test_train_step(self, model_pool):
        """Test training step."""
        router = RouteLLMRouter(model_pool=model_pool, device="cpu")
        optimizer = torch.optim.Adam(router.classifier.parameters(), lr=1e-4)

        batch = ["Test 1", "Test 2"]
        labels = torch.tensor([[1, 0, 0], [0, 1, 0]])

        loss = router.train_step(batch, labels, optimizer)

        assert isinstance(loss, float)
        assert loss >= 0


class TestIRTRouter:
    """Tests for IRT-Router baseline."""

    def test_initialization(self, model_pool):
        """Test router initialization."""
        router = IRTRouter(model_pool=model_pool)
        assert router.model_pool == model_pool

    def test_predict_success_probability(self, model_pool, test_prompt):
        """Test success probability prediction."""
        router = IRTRouter(model_pool=model_pool)

        for model in model_pool:
            prob = router.predict_success_probability(test_prompt, model)
            assert 0 <= prob <= 1

    def test_route(self, model_pool, test_prompt):
        """Test routing decision."""
        router = IRTRouter(model_pool=model_pool)
        selected = router.route(test_prompt)

        assert selected in model_pool

    def test_fit_parameters(self, model_pool):
        """Test parameter fitting."""
        router = IRTRouter(model_pool=model_pool)

        training_data = [
            ("Easy question", model_pool[0], True),
            ("Easy question", model_pool[1], True),
            ("Hard question", model_pool[0], False),
            ("Hard question", model_pool[1], True)
        ]

        router.fit_parameters(training_data, num_iterations=10)

        # Check that parameters were updated
        assert len(router.parameters.prompt_difficulties) > 0
        assert len(router.parameters.model_abilities) == len(model_pool)


class TestMixLLMRouter:
    """Tests for MixLLM baseline."""

    def test_initialization(self, model_pool):
        """Test router initialization."""
        router = MixLLMRouter(model_pool=model_pool, top_k=2, device="cpu")
        assert router.model_pool == model_pool
        assert router.top_k == 2

    def test_route(self, model_pool, test_prompt):
        """Test routing decision."""
        router = MixLLMRouter(model_pool=model_pool, device="cpu")
        selected = router.route(test_prompt)

        assert selected in model_pool

    def test_route_top_k(self, model_pool, test_prompt):
        """Test top-k routing."""
        k = 2
        router = MixLLMRouter(model_pool=model_pool, top_k=k, device="cpu")
        top_k = router.route_top_k(test_prompt)

        assert len(top_k) == k
        for model, weight in top_k:
            assert model in model_pool
            assert 0 <= weight <= 1

    def test_train_step(self, model_pool):
        """Test training step."""
        router = MixLLMRouter(model_pool=model_pool, device="cpu")
        optimizer = torch.optim.Adam(router.gating_network.parameters(), lr=1e-4)

        batch = ["Test 1", "Test 2"]
        targets = torch.tensor([
            [0.5, 0.3, 0.2],
            [0.2, 0.6, 0.2]
        ])

        loss = router.train_step(batch, targets, optimizer)

        assert isinstance(loss, float)
        assert loss >= 0


class TestBESTRouter:
    """Tests for BEST-Route baseline."""

    def test_initialization(self, model_pool):
        """Test router initialization."""
        router = BESTRouter(model_pool=model_pool)
        assert router.model_pool == model_pool

    def test_sample_quality(self, model_pool):
        """Test quality sampling."""
        router = BESTRouter(model_pool=model_pool)

        for model in model_pool:
            quality = router.sample_quality(model)
            assert 0 <= quality <= 1

    def test_route(self, model_pool, test_prompt):
        """Test routing decision."""
        router = BESTRouter(model_pool=model_pool)
        selected = router.route(test_prompt)

        assert selected in model_pool

    def test_update(self, model_pool):
        """Test Bayesian update."""
        router = BESTRouter(model_pool=model_pool)
        model = model_pool[0]

        initial_mean = router.get_posterior_mean(model)
        initial_trials = router.stats[model].total_trials

        # Update with success
        router.update(model, success=True)

        assert router.stats[model].total_trials == initial_trials + 1
        assert router.get_posterior_mean(model) != initial_mean

    def test_get_model_stats(self, model_pool):
        """Test statistics retrieval."""
        router = BESTRouter(model_pool=model_pool)
        stats = router.get_model_stats()

        assert len(stats) == len(model_pool)
        for model, values in stats.items():
            assert "posterior_mean" in values
            assert "posterior_variance" in values
            assert "total_trials" in values


class TestCascadeRouter:
    """Tests for Cascade-Routing baseline."""

    def test_initialization(self, model_pool):
        """Test router initialization."""
        router = CascadeRouter(model_pool=model_pool)
        assert router.model_pool == model_pool
        assert len(router.stages) > 0

    def test_route(self, model_pool, test_prompt):
        """Test routing through cascade."""
        def oracle_fn(prompt, model):
            idx = model_pool.index(model)
            return (idx + 1) / len(model_pool)

        router = CascadeRouter(model_pool=model_pool)
        selected, stage_idx, visited = router.route(
            test_prompt,
            oracle_confidence_fn=oracle_fn
        )

        assert selected in model_pool
        assert stage_idx >= 0
        assert len(visited) > 0

    def test_custom_config(self, model_pool):
        """Test custom cascade configuration."""
        config = [
            {"model": model_pool[0], "confidence_threshold": 0.9, "cost": 1.0},
            {"model": model_pool[1], "confidence_threshold": 0.7, "cost": 2.0},
            {"model": model_pool[2], "confidence_threshold": 0.0, "cost": 3.0}
        ]

        router = CascadeRouter(model_pool=model_pool, cascade_config=config)

        assert len(router.stages) == 3
        assert router.stages[0].confidence_threshold == 0.9


class TestHeteroMILPRouter:
    """Tests for HeteroGPU-MILP baseline."""

    def test_initialization(self, model_pool):
        """Test router initialization."""
        from wmsched_llm.baselines.hetero_milp import GPUResource

        gpu_resources = [
            GPUResource("gpu0", "RTX4090", 24000, 8.9),
            GPUResource("gpu1", "RTX4090", 24000, 8.9)
        ]

        router = HeteroMILPRouter(
            model_pool=model_pool,
            gpu_resources=gpu_resources
        )

        assert router.model_pool == model_pool
        assert len(router.gpu_resources) == 2

    def test_route(self, model_pool):
        """Test single request routing."""
        from wmsched_llm.baselines.hetero_milp import GPUResource

        gpu_resources = [
            GPUResource("gpu0", "RTX4090", 24000, 8.9)
        ]

        router = HeteroMILPRouter(
            model_pool=model_pool,
            gpu_resources=gpu_resources
        )

        model, gpu = router.route(
            prompt="Test",
            request_id="req1",
            model_requirements={
                model_pool[0]: 2000,
                model_pool[1]: 4000
            },
            priority=1.0
        )

        assert model in model_pool
        assert gpu == "gpu0"

    def test_solve_assignment(self, model_pool):
        """Test batch assignment."""
        from wmsched_llm.baselines.hetero_milp import GPUResource, RequestSpec

        gpu_resources = [
            GPUResource("gpu0", "RTX4090", 24000, 8.9),
            GPUResource("gpu1", "RTX4090", 24000, 8.9)
        ]

        router = HeteroMILPRouter(
            model_pool=model_pool,
            gpu_resources=gpu_resources
        )

        requests = [
            RequestSpec(
                request_id="req1",
                model_requirements={model_pool[0]: 2000},
                deadline_ms=500,
                priority=1.0
            ),
            RequestSpec(
                request_id="req2",
                model_requirements={model_pool[1]: 4000},
                deadline_ms=500,
                priority=2.0
            )
        ]

        assignments = router.solve_assignment(requests)

        assert len(assignments) <= len(requests)
        for req_id, (model, gpu) in assignments.items():
            assert model in model_pool
            assert gpu in ["gpu0", "gpu1"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
