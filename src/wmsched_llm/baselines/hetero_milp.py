"""HeteroGPU-MILP baseline (ICML 2025).

Mixed-Integer Linear Programming for heterogeneous GPU scheduling.
Paper: "Optimal Scheduling for Heterogeneous GPU Clusters"

Key concepts:
- MILP formulation for assignment problem
- Considers hardware heterogeneity (different GPU types)
- Optimizes for throughput + fairness + resource utilization
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass


@dataclass
class GPUResource:
    """GPU resource specification."""
    gpu_id: str
    gpu_type: str  # e.g., "RTX4090", "A100"
    memory_mb: float
    compute_capability: float


@dataclass
class RequestSpec:
    """Request specification for MILP."""
    request_id: str
    model_requirements: Dict[str, float]  # {model: memory_mb}
    deadline_ms: float
    priority: float
    latency_ms: Optional[Dict[str, float]] = None


class HeteroMILPRouter:
    """MILP-based router for heterogeneous GPU scheduling."""

    def __init__(
        self,
        model_pool: List[str],
        gpu_resources: List[GPUResource],
        use_solver: str = "milp"
    ):
        """
        Args:
            model_pool: List of model identifiers
            gpu_resources: List of available GPU resources
            use_solver: Solver backend ("greedy" fallback or "milp")
        """
        self.model_pool = model_pool
        self.gpu_resources = gpu_resources
        self.use_solver = use_solver

        if use_solver == "milp":
            try:
                import pulp
                self.solver_available = True
            except ImportError:
                raise RuntimeError("Hetero-MILP-adapted requires PuLP")
        else:
            self.solver_available = False

    def solve_assignment(
        self,
        requests: List[RequestSpec],
        current_allocations: Optional[Dict[str, str]] = None
    ) -> Dict[str, Tuple[str, str]]:
        """
        Solve assignment problem: requests → (model, GPU).

        MILP formulation:
        - Decision variables: x[r, m, g] ∈ {0, 1}
          x[r, m, g] = 1 if request r assigned to model m on GPU g
        - Objective: maximize utility (throughput, priority)
        - Constraints:
          * Each request assigned to at most one (model, GPU)
          * GPU memory capacity
          * Model compatibility

        Args:
            requests: List of requests to schedule
            current_allocations: {request_id: (model, gpu_id)} - existing allocations

        Returns:
            assignments: {request_id: (model, gpu_id)}
        """
        if self.use_solver == "milp" and self.solver_available:
            return self._solve_milp(requests, current_allocations)
        else:
            return self._solve_greedy(requests, current_allocations)

    def _solve_greedy(
        self,
        requests: List[RequestSpec],
        current_allocations: Optional[Dict[str, str]] = None
    ) -> Dict[str, Tuple[str, str]]:
        """
        Greedy assignment: highest priority first.

        Args:
            requests: List of requests
            current_allocations: Existing allocations

        Returns:
            assignments: {request_id: (model, gpu_id)}
        """
        assignments = current_allocations.copy() if current_allocations else {}

        # Track available GPU memory
        gpu_available_memory = {
            gpu.gpu_id: gpu.memory_mb for gpu in self.gpu_resources
        }

        # Subtract current allocations
        for req_id, (model, gpu_id) in assignments.items():
            # Find request to get memory requirement
            req = next((r for r in requests if r.request_id == req_id), None)
            if req and model in req.model_requirements:
                memory = req.model_requirements[model]
                gpu_available_memory[gpu_id] -= memory

        # Sort requests by priority descending
        sorted_requests = sorted(requests, key=lambda r: r.priority, reverse=True)

        for request in sorted_requests:
            if request.request_id in assignments:
                continue  # Already assigned

            # Try each model in pool
            best_assignment = None
            best_score = -float('inf')

            for model in self.model_pool:
                if model not in request.model_requirements:
                    continue

                memory_required = request.model_requirements[model]

                # Find GPU with enough memory
                for gpu in self.gpu_resources:
                    if gpu_available_memory[gpu.gpu_id] >= memory_required:
                        # Compute score (simple: prefer smaller models, less memory)
                        score = request.priority - memory_required / 1000.0

                        if score > best_score:
                            best_score = score
                            best_assignment = (model, gpu.gpu_id, memory_required)

            if best_assignment:
                model, gpu_id, memory = best_assignment
                assignments[request.request_id] = (model, gpu_id)
                gpu_available_memory[gpu_id] -= memory

        return assignments

    def _solve_milp(
        self,
        requests: List[RequestSpec],
        current_allocations: Optional[Dict[str, str]] = None
    ) -> Dict[str, Tuple[str, str]]:
        """
        Solve the binary request/model/device assignment with PuLP.

        Returns:
            assignments: {request_id: (model, gpu_id)}
        """
        import pulp

        problem = pulp.LpProblem("heterogeneous_llm_assignment", pulp.LpMaximize)
        variables = {}
        for request in requests:
            for model, memory in request.model_requirements.items():
                if model not in self.model_pool:
                    continue
                if request.latency_ms and request.latency_ms.get(model, float("inf")) > request.deadline_ms:
                    continue
                for gpu in self.gpu_resources:
                    if memory <= gpu.memory_mb:
                        variables[(request.request_id, model, gpu.gpu_id)] = pulp.LpVariable(
                            f"x_{request.request_id}_{self.model_pool.index(model)}_{gpu.gpu_id}",
                            cat=pulp.const.LpBinary,
                        )

        for request in requests:
            relevant = [value for (rid, _, _), value in variables.items() if rid == request.request_id]
            if relevant:
                problem += pulp.lpSum(relevant) <= 1
        for gpu in self.gpu_resources:
            problem += pulp.lpSum(
                request.model_requirements[model] * variable
                for (rid, model, gid), variable in variables.items()
                for request in requests
                if request.request_id == rid and gid == gpu.gpu_id
            ) <= gpu.memory_mb

        priorities = {request.request_id: request.priority for request in requests}
        problem += pulp.lpSum(
            (priorities[rid] - 1e-6 * next(
                request.model_requirements[model] for request in requests if request.request_id == rid
            )) * variable
            for (rid, model, _), variable in variables.items()
        )
        problem.solve(pulp.PULP_CBC_CMD(msg=False))
        assignments = dict(current_allocations or {})
        for key, variable in variables.items():
            if variable.value() is not None and variable.value() > 0.5:
                request_id, model, gpu_id = key
                assignments[request_id] = (model, gpu_id)
        return assignments

    def route(
        self,
        prompt: str,
        request_id: str,
        model_requirements: Dict[str, float],
        priority: float = 1.0,
        deadline_ms: float = 1000.0
    ) -> Tuple[str, str]:
        """
        Route a single request.

        Args:
            prompt: Input prompt (not used in MILP)
            request_id: Request identifier
            model_requirements: {model: memory_mb}
            priority: Request priority
            deadline_ms: Deadline

        Returns:
            (selected_model, selected_gpu)
        """
        request = RequestSpec(
            request_id=request_id,
            model_requirements=model_requirements,
            deadline_ms=deadline_ms,
            priority=priority
        )

        assignments = self.solve_assignment([request])

        if request_id in assignments:
            return assignments[request_id]
        else:
            raise ValueError(f"Could not assign request {request_id}")


def main():
    """Test HeteroGPU-MILP router."""
    print("[Test] HeteroGPU-MILP Router")

    model_pool = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B",
    ]

    gpu_resources = [
        GPUResource(
            gpu_id="gpu0",
            gpu_type="RTX4090",
            memory_mb=24000,
            compute_capability=8.9
        ),
        GPUResource(
            gpu_id="gpu1",
            gpu_type="RTX4090",
            memory_mb=24000,
            compute_capability=8.9
        ),
    ]

    router = HeteroMILPRouter(
        model_pool=model_pool,
        gpu_resources=gpu_resources,
        use_solver="greedy"
    )

    # Create test requests
    requests = [
        RequestSpec(
            request_id="req1",
            model_requirements={
                "Qwen/Qwen2.5-0.5B": 2000,
                "Qwen/Qwen2.5-1.5B": 4000,
                "Qwen/Qwen2.5-4B": 10000
            },
            deadline_ms=500,
            priority=1.0
        ),
        RequestSpec(
            request_id="req2",
            model_requirements={
                "Qwen/Qwen2.5-0.5B": 2000,
                "Qwen/Qwen2.5-1.5B": 4000,
            },
            deadline_ms=300,
            priority=2.0  # Higher priority
        ),
        RequestSpec(
            request_id="req3",
            model_requirements={
                "Qwen/Qwen2.5-4B": 10000,
            },
            deadline_ms=1000,
            priority=0.5
        ),
    ]

    print("\n  Solving assignment for 3 requests...")
    assignments = router.solve_assignment(requests)

    print("\n  Assignments:")
    for req_id, (model, gpu_id) in assignments.items():
        print(f"    {req_id}: {model} on {gpu_id}")

    # Test single routing
    print("\n  Testing single request routing...")
    model, gpu = router.route(
        prompt="Test prompt",
        request_id="req_single",
        model_requirements={
            "Qwen/Qwen2.5-0.5B": 2000,
            "Qwen/Qwen2.5-1.5B": 4000,
        },
        priority=1.5
    )
    print(f"    Routed to: {model} on {gpu}")

    print("\n[Test] HeteroGPU-MILP router OK!")


if __name__ == "__main__":
    main()
