import pytest
import torch

from wmsched_llm.baselines.best_route import BESTRouter
from wmsched_llm.baselines.common import ADAPTED_METHOD_NAMES, HashingTextEncoder
from wmsched_llm.baselines.hetero_milp import GPUResource, HeteroMILPRouter, RequestSpec
from wmsched_llm.baselines.mixllm import MixLLMRouter
from wmsched_llm.baselines.routellm import RouteLLMRouter


POOL = ["small", "large"]


def test_hashing_features_are_deterministic_not_random():
    encoder = HashingTextEncoder(16)
    assert torch.equal(encoder.encode("same prompt"), encoder.encode("same prompt"))


@pytest.mark.parametrize("router", [RouteLLMRouter, MixLLMRouter])
def test_learned_baseline_refuses_missing_checkpoint_in_evaluation(router, tmp_path):
    with pytest.raises(FileNotFoundError):
        router(POOL, checkpoint_path=tmp_path / "missing.pt", evaluation_mode=True)


def test_best_route_is_reproducible_with_same_seed():
    left = BESTRouter(POOL, seed=12)
    right = BESTRouter(POOL, seed=12)
    assert [left.route("p") for _ in range(5)] == [right.route("p") for _ in range(5)]


def test_milp_honors_memory_and_deadline():
    router = HeteroMILPRouter(POOL, [GPUResource("g0", "gpu", 4, 1.0)])
    requests = [
        RequestSpec("r1", {"small": 3, "large": 5}, 10, 2, {"small": 5, "large": 5}),
        RequestSpec("r2", {"small": 3}, 10, 1, {"small": 20}),
    ]
    assignments = router.solve_assignment(requests)
    assert assignments == {"r1": ("small", "g0")}


def test_every_reported_baseline_name_is_marked_adapted():
    assert all(name.endswith("-adapted") for name in ADAPTED_METHOD_NAMES.values())
