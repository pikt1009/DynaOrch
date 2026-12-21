"""Fast request orchestration: masking, GRPO proposal and world-model reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Protocol, Tuple

import torch

from ..schemas import ActionMask, LocationType, RequestSchema, SafetyAttributes, TaskType
from .reservations import ReservationManager


class CandidatePlanner(Protocol):
    def score_candidates(
        self, state: torch.Tensor, indices: list[int], horizon: int, particles: int
    ) -> dict[int, dict[str, Any]]:
        ...


class RSSMPlanner:
    """Adapt the recurrent world model to candidate-wise particle scoring."""

    def __init__(self, model, seed: int = 0):
        self.model = model
        self.seed = seed

    def score_candidates(
        self, state: torch.Tensor, indices: list[int], horizon: int, particles: int
    ) -> dict[int, dict[str, Any]]:
        if horizon <= 0 or particles <= 0:
            raise ValueError("horizon and particles must be positive")
        model_state = state
        if model_state.shape[1] < self.model.state_dim:
            model_state = torch.nn.functional.pad(
                model_state, (0, self.model.state_dim - model_state.shape[1])
            )
        model_state = model_state[:, : self.model.state_dim]
        scores: dict[int, dict[str, Any]] = {}
        for index in indices:
            if index >= self.model.action_dim:
                raise ValueError("Candidate index exceeds RSSM action dimension")
            action = torch.nn.functional.one_hot(
                torch.tensor(index), self.model.action_dim
            ).float()
            actions = action.view(1, 1, -1).repeat(particles, horizon, 1)
            states = model_state.view(1, 1, -1).repeat(particles, horizon, 1)
            trajectory = self.model.rollout(
                torch.zeros(particles, self.model.hidden_dim),
                torch.zeros(particles, self.model.latent_dim),
                actions,
                states,
                horizon,
                seed=self.seed + index,
            )
            quality = trajectory["quality_prob"].mean(dim=(1, 2))
            latency = trajectory["latency"].mean(dim=(1, 2))
            constraint = trajectory["constraint_violation_prob"].mean(dim=(1, 2))
            scores[index] = {
                "quality": float(quality.mean().detach()),
                "latency_samples": [float(value) for value in latency.detach()],
                "constraint_probability": float(constraint.mean().detach()),
            }
        return scores


@dataclass
class ParentLedger:
    request_id: str
    deadline_ms: float
    token_budget: int
    max_sub_calls: int
    quality_threshold: float
    privacy_scope: LocationType
    current_sub_calls: int = 0
    tokens_used: int = 0


class FastOrchestrator:
    def __init__(
        self,
        difficulty_estimator,
        grpo_router,
        world_model: CandidatePlanner,
        content_guard,
        resident_instances: Mapping[str, dict],
        reservations: ReservationManager,
        *,
        horizon: int = 4,
        particles: int = 8,
        top_k: int = 5,
        risk_weight: float = 0.25,
        constraint_weight: float = 1.0,
        switch_weight: float = 0.01,
        probe_backend: Any | None = None,
        probe_instance_key: str | None = None,
        probe_latency_budget_ms: float = 0.0,
    ) -> None:
        self.difficulty_estimator = difficulty_estimator
        self.grpo_router = grpo_router
        self.world_model = world_model
        self.content_guard = content_guard
        self.resident_instances = dict(resident_instances)
        self.instance_keys = list(resident_instances)
        self.reservations = reservations
        self.horizon = horizon
        self.particles = particles
        self.top_k = top_k
        self.risk_weight = risk_weight
        self.constraint_weight = constraint_weight
        self.switch_weight = switch_weight
        if probe_latency_budget_ms < 0:
            raise ValueError("probe latency budget must be non-negative")
        self.probe_backend = probe_backend
        self.probe_instance_key = probe_instance_key
        self.probe_latency_budget_ms = float(probe_latency_budget_ms)
        self.parent_ledgers: Dict[str, ParentLedger] = {}

    @property
    def state_dim(self) -> int:
        return self.grpo_router.policy_net[0].in_features

    def create_action_mask(
        self,
        request: RequestSchema,
        safety_attrs: SafetyAttributes,
        resident_instances: Mapping[str, dict],
    ) -> ActionMask:
        allowed = []
        for key, info in resident_instances.items():
            if safety_attrs.privacy_scope == LocationType.PRIVATE:
                if info.get("location") != LocationType.PRIVATE:
                    continue
            if (not info.get("healthy", False) or not info.get("resident", True)
                    or info.get("draining", False)):
                continue
            if safety_attrs.requires_sandbox and not info.get("has_sandbox", False):
                continue
            allowed.append(key)
        return ActionMask(allowed_instances=allowed, reason="privacy, health and sandbox mask")

    def build_state(
        self,
        request: RequestSchema,
        system_state: Mapping[str, float],
        difficulty: Mapping[str, float] | None = None,
    ) -> torch.Tensor:
        probabilities = difficulty or {
            "level_0": 0.0, "level_1": 0.0, "level_2": 0.0, "level_3": 0.0, "bot": 0.0
        }
        values = [float(probabilities.get(name, 0.0)) for name in (
            "level_0", "level_1", "level_2", "level_3", "bot"
        )]
        values.extend([
            min(request.input_tokens / 4096.0, 1.0),
            min(request.predicted_output_tokens / 4096.0, 1.0),
            min(request.deadline_ms / 60_000.0, 1.0),
        ])
        values.extend(float(system_state[key]) for key in sorted(system_state))
        values = (values + [0.0] * self.state_dim)[: self.state_dim]
        return torch.tensor([values], dtype=torch.float32)

    @staticmethod
    def _cvar(samples: list[float], alpha: float = 0.9) -> float:
        if not samples:
            return 0.0
        ordered = sorted(float(value) for value in samples)
        start = min(len(ordered) - 1, int(alpha * len(ordered)))
        tail = ordered[start:]
        return sum(tail) / len(tail)

    def _utility(self, key: str, score: Mapping[str, Any], current_instance: str | None) -> float:
        if "utility" in score:
            utility = float(score["utility"])
        else:
            quality = float(score.get("quality", 0.0))
            latency_risk = self._cvar(list(score.get("latency_samples", [])))
            constraint_risk = float(score.get("constraint_probability", 0.0))
            utility = quality - self.risk_weight * latency_risk - self.constraint_weight * constraint_risk
        if current_instance is not None and key != current_instance:
            utility -= self.switch_weight * float(
                self.resident_instances[key].get("routing_overhead_ms", 0.0)
            )
        return utility

    def route_request(
        self,
        request: RequestSchema,
        system_state: Mapping[str, float] | None = None,
        current_instance: str | None = None,
        candidate_keys: list[str] | None = None,
    ) -> Tuple[str, Dict[str, Any]]:
        content_risk = float(self.content_guard.check_input(request.prompt))
        if content_risk > 0.8:
            raise ValueError(f"Request {request.request_id} rejected by content guard")
        attrs = SafetyAttributes(
            content_risk=content_risk,
            privacy_scope=request.privacy_scope,
            requires_sandbox=request.task_type.value == "code",
        )
        action_mask = self.create_action_mask(request, attrs, self.resident_instances)
        if candidate_keys is not None:
            requested = set(candidate_keys)
            action_mask.allowed_instances = [
                key for key in action_mask.allowed_instances if key in requested
            ]
        if not action_mask.allowed_instances:
            raise RuntimeError(f"No feasible candidate for {request.request_id}")
        probe_enabled = self.probe_backend is not None and self.probe_instance_key is not None
        # A probe is a real request: the same privacy/residency mask applies.
        probe_resident = self.probe_instance_key in self.create_action_mask(
            request, attrs, self.resident_instances).allowed_instances
        available_probe_budget = float((system_state or {}).get("probe_budget_ms", 0.0))
        remaining_deadline = request.deadline_ms - float((system_state or {}).get("elapsed_request_ms", 0.0))
        available_probe_budget = min(available_probe_budget, remaining_deadline)
        probe_budget_allows = available_probe_budget >= self.probe_latency_budget_ms
        probe_reserved = False
        if probe_enabled and probe_resident and probe_budget_allows:
            try:
                self.reservations.acquire(self.probe_instance_key)
                probe_reserved = True
            except (RuntimeError, KeyError):
                probe_resident = False
        try:
            difficulty = self.difficulty_estimator.estimate(
                request.prompt,
                request.task_type,
                request.input_tokens,
                request.predicted_output_tokens,
                probe_backend=self.probe_backend,
                enable_stage2=probe_enabled,
                has_small_model_resident=probe_resident,
                time_budget_allows=probe_budget_allows,
            )
        finally:
            if probe_reserved:
                self.reservations.release(self.probe_instance_key)
        state = self.build_state(request, system_state or {}, difficulty["probabilities"])
        mask = torch.tensor(
            [[float(key in action_mask.allowed_instances) for key in self.instance_keys]],
            dtype=torch.float32,
        )
        indices, probabilities = self.grpo_router.select_top_k(
            state, mask, k=min(self.top_k, len(action_mask.allowed_instances))
        )
        candidate_indices = [int(index) for index in indices[0].tolist()]
        scores = self.world_model.score_candidates(
            state, candidate_indices, self.horizon, self.particles
        )
        utilities = {
            index: self._utility(self.instance_keys[index], scores[index], current_instance)
            for index in candidate_indices
        }
        selected_index = max(candidate_indices, key=lambda index: (utilities[index], -index))
        grpo_first = self.instance_keys[candidate_indices[0]]
        selected = self.instance_keys[selected_index]
        return selected, {
            "selected_instance": selected,
            "request_target_changed": current_instance is not None and selected != current_instance,
            "reconfiguration_performed": False,
            "difficulty": difficulty["predicted_level"],
            "confidence": difficulty["confidence"],
            "used_stage2": bool(difficulty.get("used_stage2", False)),
            "probe_reason": difficulty.get("probe_reason", "stage2_disabled"),
            "probe_latency_ms": float(difficulty.get("probe_latency_ms", 0.0)),
            "probe_error": difficulty.get("probe_error"),
            "content_risk": content_risk,
            "top_k_candidates": [self.instance_keys[index] for index in candidate_indices],
            "top_k_probabilities": [float(value) for value in probabilities[0].tolist()],
            "grpo_first": grpo_first,
            "world_model_changed_ranking": selected != grpo_first,
            "world_model_scores": scores,
            "utilities": utilities,
        }

    def route_event(self, event: Any, candidate_models: list[str]) -> str:
        """Adapt a replay event to the canonical request and state contracts."""
        sample = dict(getattr(event, "sample", {}) or {})
        input_tokens = int(sample.get("input_tokens", max(1, len(event.prompt.split()))))
        output_tokens = int(
            sample.get("predicted_output_tokens", sample.get("response_tokens", 1))
        )
        request = RequestSchema(
            request_id=str(event.request_id),
            task_type=TaskType(str(event.task_type)),
            prompt=str(event.prompt),
            input_tokens=max(1, input_tokens),
            predicted_output_tokens=max(1, output_tokens),
            deadline_ms=float(event.deadline_ms),
            quality_threshold=float(sample.get("quality_threshold", 0.0)),
            privacy_scope=LocationType(str(sample.get("privacy_scope", "cloud"))),
            arrival_time=float(event.arrival_time),
        )
        state_keys = (
            "arrival_rate", "queue_depth", "gpu_utilization", "memory_pressure",
            "temperature", "battery_level",
        )
        system_state = {
            key: float(sample[key]) for key in state_keys if sample.get(key) is not None
        }
        selected, _ = self.route_request(
            request,
            system_state,
            current_instance=sample.get("current_instance"),
            candidate_keys=candidate_models,
        )
        return selected

    def dispatch(
        self,
        request: RequestSchema,
        system_state: Mapping[str, float],
        executor: Callable[[str, RequestSchema], Any],
        current_instance: str | None = None,
    ) -> Any:
        selected, _ = self.route_request(request, system_state, current_instance)
        with self.reservations.reserve(selected):
            return executor(selected, request)
