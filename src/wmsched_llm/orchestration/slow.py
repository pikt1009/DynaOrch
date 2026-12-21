"""Slow orchestration with sustained-drift gating and transactional rollout."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Dict, List, Protocol, Set


@dataclass
class ResidencyCandidate:
    instances: Set[str]
    expected_quality: float
    expected_jssr: float
    deployment_cost: float
    memory_usage: float
    node_memory_usage: Dict[str, float] = field(default_factory=dict)
    instance_resources: Dict[str, tuple[str, float]] = field(default_factory=dict)


class DeploymentBackend(Protocol):
    def verify(self, key: str) -> bool: ...
    def load(self, key: str) -> bool: ...
    def warmup(self, key: str) -> bool: ...
    def health(self, key: str) -> bool: ...
    def canary_test(self, key: str) -> bool: ...
    def drain(self, key: str) -> None: ...
    def unload(self, key: str) -> None: ...


class SlowOrchestrator:
    def __init__(
        self,
        adjustment_interval_sec: int = 60,
        cooldown_sec: int = 300,
        max_memory_mb: float = 20_000,
        backend: DeploymentBackend | None = None,
        clock: Callable[[], float] = time.time,
        node_memory_budgets_mb: Dict[str, float] | None = None,
    ) -> None:
        self.adjustment_interval_sec = adjustment_interval_sec
        self.cooldown_sec = cooldown_sec
        self.max_memory_mb = max_memory_mb
        self.node_memory_budgets_mb = dict(node_memory_budgets_mb or {})
        if (not math.isfinite(max_memory_mb) or max_memory_mb <= 0
                or any(not math.isfinite(value) or value <= 0 for value in self.node_memory_budgets_mb.values())):
            raise ValueError('Memory budgets must be finite and positive')
        self.backend = backend
        self.clock = clock
        self.last_adjustment_time = 0.0
        self.current_resident_set: Set[str] = set()

    def should_trigger(
        self, workload_windows: List[Dict], num_consecutive_changes: int = 3
    ) -> bool:
        if self.clock() - self.last_adjustment_time < self.cooldown_sec:
            return False
        if len(workload_windows) < num_consecutive_changes:
            return False
        recent = workload_windows[-num_consecutive_changes:]
        return all(bool(window.get("drift", False)) for window in recent)

    def plan_residency(
        self,
        workload_forecast: Dict,
        candidate_pool: List[Dict],
        current_resident: Set[str],
    ) -> ResidencyCandidate:
        selected: Set[str] = set()
        memory = 0.0
        quality = 0.0
        deployment_cost = 0.0
        node_memory: Dict[str, float] = {}
        keys = [item['instance_key'] for item in candidate_pool]
        if len(keys) != len(set(keys)):
            raise ValueError('Resident instance keys must be unique across nodes')
        for item in candidate_pool:
            if not math.isfinite(float(item['memory_mb'])) or float(item['memory_mb']) < 0:
                raise ValueError('Candidate memory must be finite and nonnegative')
            if self.node_memory_budgets_mb and item.get('node_id') not in self.node_memory_budgets_mb:
                raise ValueError('Candidate references an unknown node')
        ranked = sorted(
            candidate_pool,
            key=lambda item: (
                float(item.get("expected_demand", 1.0)) * float(item.get("quality", 0.0))
                / max(float(item["memory_mb"]), 1.0),
                item["instance_key"],
            ),
            reverse=True,
        )
        for candidate in ranked:
            candidate_memory = float(candidate["memory_mb"])
            if memory + candidate_memory > self.max_memory_mb:
                continue
            node = candidate.get('node_id', 'default')
            used = node_memory.get(node, 0.)
            if (self.node_memory_budgets_mb
                    and used + candidate_memory > self.node_memory_budgets_mb[node]):
                continue
            key = candidate["instance_key"]
            selected.add(key)
            memory += candidate_memory
            node_memory[node] = used + candidate_memory
            quality += float(candidate.get("quality", 0.0))
            if key not in current_resident:
                deployment_cost += float(candidate.get("load_time_ms", 0.0))
        expected_quality = quality / len(selected) if selected else 0.0
        expected_jssr = float(workload_forecast.get("predicted_jssr", 0.0))
        return ResidencyCandidate(
            selected, expected_quality, expected_jssr, deployment_cost, memory, node_memory,
            {item['instance_key']: (item.get('node_id', 'default'), float(item['memory_mb'])) for item in candidate_pool}
        )

    def execute_deployment(
        self, new_config: ResidencyCandidate, current_resident: Set[str]
    ) -> Dict:
        if self.backend is None:
            raise RuntimeError("Slow orchestration requires a deployment backend")
        if (not math.isfinite(new_config.memory_usage) or new_config.memory_usage < 0
                or new_config.memory_usage > self.max_memory_mb):
            raise ValueError('Deployment exceeds global memory budget')
        active = current_resident | new_config.instances
        if new_config.instance_resources and all(key in new_config.instance_resources for key in active):
            memory = [new_config.instance_resources[key][1] for key in active]
            if (any(not math.isfinite(value) or value < 0 for value in memory)
                    or sum(memory) > self.max_memory_mb):
                raise ValueError('Deployment transition peak exceeds global memory budget')
        if self.node_memory_budgets_mb:
            if (not math.isclose(sum(new_config.node_memory_usage.values()), new_config.memory_usage)
                    or new_config.memory_usage > self.max_memory_mb
                    or any(node not in self.node_memory_budgets_mb or not math.isfinite(usage)
                           or usage < 0 or usage > self.node_memory_budgets_mb[node]
                           for node, usage in new_config.node_memory_usage.items())):
                raise ValueError('Deployment exceeds node or aggregate memory budget')
            peak: Dict[str, float] = {}
            for key in current_resident | new_config.instances:
                if key not in new_config.instance_resources:
                    raise ValueError('Missing instance profile for transition peak check')
                node, memory = new_config.instance_resources[key]
                if node not in self.node_memory_budgets_mb or not math.isfinite(memory) or memory < 0:
                    raise ValueError('Invalid instance profile for transition peak check')
                peak[node] = peak.get(node, 0.) + memory
            if (sum(peak.values()) > self.max_memory_mb
                    or any(value > self.node_memory_budgets_mb[node] for node, value in peak.items())):
                raise ValueError('Deployment transition peak exceeds memory budget; load-before-unload is unsafe')
        original = set(current_resident)
        staged: Set[str] = set()
        log: list[str] = []
        try:
            for key in sorted(new_config.instances - original):
                for operation in (
                    self.backend.verify,
                    self.backend.load,
                    self.backend.warmup,
                    self.backend.health,
                    self.backend.canary_test,
                ):
                    if operation == self.backend.load:
                        staged.add(key)
                    if operation(key) is not True:
                        raise RuntimeError(f"{operation.__name__} failed for {key}")
                staged.add(key)
                log.append(f"registered:{key}")

            committed = original | staged
            for key in sorted(original - new_config.instances):
                self.backend.drain(key)
                self.backend.unload(key)
                committed.remove(key)
                log.append(f"unloaded:{key}")
            current_resident.clear()
            current_resident.update(committed)
            self.current_resident_set = set(committed)
            self.last_adjustment_time = self.clock()
            return {"success": True, "new_resident_set": sorted(committed), "deployment_log": log}
        except Exception as exc:
            for key in sorted(staged):
                self.backend.unload(key)
            self.current_resident_set = original
            return {
                "success": False,
                "new_resident_set": sorted(original),
                "deployment_log": log + [f"rollback:{exc}"],
            }
