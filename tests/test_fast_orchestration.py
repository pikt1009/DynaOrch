from collections import OrderedDict

import torch

from wmsched_llm.orchestration.fast import FastOrchestrator, RSSMPlanner
from wmsched_llm.orchestration.reservations import ReservationManager
from wmsched_llm.routing.grpo import GRPORouter
from wmsched_llm.schemas import LocationType, RequestSchema, TaskType
from wmsched_llm.world_model.rssm import RSSM
from wmsched_llm.evaluation.runner import RequestEvent


class Difficulty:
    def estimate(self, *args, **kwargs):
        return {
            "probabilities": {"level_0": 0.6, "level_1": 0.2, "level_2": 0.1,
                              "level_3": 0.05, "bot": 0.05},
            "predicted_level": "level_0", "confidence": 0.6, "used_stage2": False,
        }


class RecordingDifficulty(Difficulty):
    def __init__(self, reason="stage2_used", used=True):
        self.kwargs = None
        self.reason = reason
        self.used = used

    def estimate(self, *args, **kwargs):
        self.kwargs = kwargs
        result = super().estimate(*args, **kwargs)
        result.update({
            "used_stage2": self.used,
            "probe_reason": self.reason,
            "probe_latency_ms": 7.5 if self.used else 0.0,
        })
        return result


class Guard:
    def check_input(self, text):
        return 0.0


class Planner:
    def __init__(self, scores):
        self.scores = scores

    def score_candidates(self, state, indices, horizon, particles):
        return {index: self.scores[index] for index in indices}


def request():
    return RequestSchema(
        request_id="r1", task_type=TaskType.MATH, prompt="2+2", input_tokens=3,
        predicted_output_tokens=2, deadline_ms=100, arrival_time=0,
    )


def instances():
    return OrderedDict(
        a={"location": LocationType.EDGE, "healthy": True, "has_sandbox": True,
           "switch_cost_ms": 0.0},
        b={"location": LocationType.EDGE, "healthy": True, "has_sandbox": True,
           "switch_cost_ms": 5.0},
        c={"location": LocationType.CLOUD, "healthy": False, "has_sandbox": True,
           "switch_cost_ms": 0.0},
    )


def router():
    model = GRPORouter(state_dim=10, action_dim=3, hidden_dim=8)
    for parameter in model.parameters():
        parameter.data.zero_()
    model.policy_net[-1].bias.data[:] = torch.tensor([2.0, 1.0, 9.0])
    return model


def test_state_is_deterministic_and_forbidden_candidate_is_removed():
    orchestrator = FastOrchestrator(
        Difficulty(), router(), Planner({0: {"utility": 0.2}, 1: {"utility": 0.9}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
    )
    state1 = orchestrator.build_state(request(), {"queue": 2.0, "gpu": 0.4})
    state2 = orchestrator.build_state(request(), {"queue": 2.0, "gpu": 0.4})
    assert torch.equal(state1, state2)
    selected, info = orchestrator.route_request(request(), {"queue": 2.0, "gpu": 0.4})
    assert selected == "b"
    assert "c" not in info["top_k_candidates"]


def test_world_model_changes_grpo_only_ranking():
    orchestrator = FastOrchestrator(
        Difficulty(), router(), Planner({0: {"utility": 0.1}, 1: {"utility": 1.0}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
    )
    selected, info = orchestrator.route_request(request(), {})
    assert info["grpo_first"] == "a"
    assert selected == "b"
    assert info["world_model_changed_ranking"] is True


def test_reservation_is_released_on_success_and_failure():
    reservations = ReservationManager({"a": 1, "b": 1, "c": 1})
    orchestrator = FastOrchestrator(
        Difficulty(), router(), Planner({0: {"utility": 1.0}, 1: {"utility": 0.0}}),
        Guard(), instances(), reservations,
    )
    assert orchestrator.dispatch(request(), {}, lambda key, req: "ok") == "ok"
    assert reservations.in_use("a") == 0
    try:
        orchestrator.dispatch(request(), {}, lambda key, req: (_ for _ in ()).throw(RuntimeError()))
    except RuntimeError:
        pass
    assert reservations.in_use("a") == 0


def test_rssm_planner_scores_each_candidate_with_particles():
    model = RSSM(state_dim=10, hidden_dim=8, latent_dim=3, action_dim=3, observation_dim=5)
    planner = RSSMPlanner(model, seed=4)
    scores = planner.score_candidates(torch.zeros(1, 10), [0, 2], horizon=2, particles=3)
    assert set(scores) == {0, 2}
    assert len(scores[0]["latency_samples"]) == 3
    assert 0 <= scores[0]["quality"] <= 1


def test_trace_event_is_adapted_to_wmsched_request():
    orchestrator = FastOrchestrator(
        Difficulty(), router(), Planner({0: {"utility": 1.0}, 1: {"utility": 0.0}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
    )
    event = RequestEvent(
        request_id="trace-1", arrival_time=2.5, prompt="2+2", task_type="math",
        deadline_ms=100.0, priority=1.0,
        sample={"input_tokens": 3, "predicted_output_tokens": 2, "queue_depth": 4},
    )

    selected = orchestrator.route_event(event, ["a", "b"])

    assert selected == "a"


def test_probe_is_enabled_only_for_healthy_residency_and_sufficient_budget():
    difficulty = RecordingDifficulty()
    backend = object()
    orchestrator = FastOrchestrator(
        difficulty, router(), Planner({0: {"utility": 1.0}, 1: {"utility": 0.0}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
        probe_backend=backend, probe_instance_key="a", probe_latency_budget_ms=5.0,
    )
    _, info = orchestrator.route_request(request(), {"probe_budget_ms": 10.0})

    assert difficulty.kwargs["probe_backend"] is backend
    assert difficulty.kwargs["enable_stage2"] is True
    assert difficulty.kwargs["has_small_model_resident"] is True
    assert difficulty.kwargs["time_budget_allows"] is True
    assert info["used_stage2"] is True
    assert info["probe_reason"] == "stage2_used"
    assert info["probe_latency_ms"] == 7.5


def test_missing_or_unhealthy_probe_residency_disables_probe():
    difficulty = RecordingDifficulty(reason="probe_not_resident", used=False)
    orchestrator = FastOrchestrator(
        difficulty, router(), Planner({0: {"utility": 1.0}, 1: {"utility": 0.0}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
        probe_backend=object(), probe_instance_key="missing", probe_latency_budget_ms=5.0,
    )
    orchestrator.route_request(request(), {"probe_budget_ms": 10.0})

    assert difficulty.kwargs["has_small_model_resident"] is False


def test_insufficient_probe_budget_is_forwarded_without_changing_selection():
    difficulty = RecordingDifficulty(reason="probe_budget_insufficient", used=False)
    orchestrator = FastOrchestrator(
        difficulty, router(), Planner({0: {"utility": 0.1}, 1: {"utility": 1.0}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
        probe_backend=object(), probe_instance_key="a", probe_latency_budget_ms=8.0,
    )
    selected, info = orchestrator.route_request(request(), {"probe_budget_ms": 2.0})

    assert difficulty.kwargs["time_budget_allows"] is False
    assert selected == "b"
    assert info["probe_reason"] == "probe_budget_insufficient"


def test_stage2_disabled_preserves_original_candidate_selection():
    baseline = FastOrchestrator(
        Difficulty(), router(), Planner({0: {"utility": 0.1}, 1: {"utility": 1.0}}),
        Guard(), instances(), ReservationManager({"a": 1, "b": 1, "c": 1}),
    )
    selected, info = baseline.route_request(request(), {})

    assert selected == "b"
    assert info["used_stage2"] is False
    assert info["probe_reason"] == "stage2_disabled"
