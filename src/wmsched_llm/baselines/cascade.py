"""Cascade-Routing baseline (ICML 2025).

Cascaded inference with early exit based on confidence.
Paper: "Cascade Routing: Efficient Multi-Model Inference via Early Exit"

Key concepts:
- Start with small/fast model
- Escalate to larger model if confidence < threshold
- Multi-stage cascade with learned thresholds
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class CascadeStage:
    """A stage in the cascade."""
    model: str
    confidence_threshold: float  # Escalate if confidence < threshold
    cost: float  # Inference cost


class CascadeRouter:
    """Cascade routing with learned confidence thresholds."""

    def __init__(
        self,
        model_pool: List[str],
        cascade_config: Optional[List[Dict]] = None,
        config_path: Optional[Path] = None
    ):
        """
        Args:
            model_pool: List of model identifiers (ordered small→large)
            cascade_config: [{model, confidence_threshold, cost}, ...]
            config_path: Path to saved cascade configuration
        """
        self.model_pool = model_pool

        # Load or initialize cascade stages
        if config_path and config_path.exists():
            self.stages = self._load_config(config_path)
            print(f"[Cascade] Loaded config from {config_path}")
        elif cascade_config:
            self.stages = [
                CascadeStage(
                    model=stage["model"],
                    confidence_threshold=stage["confidence_threshold"],
                    cost=stage.get("cost", 0.0)
                )
                for stage in cascade_config
            ]
            print(f"[Cascade] Initialized with {len(self.stages)} stages")
        else:
            # Default: linear cascade with fixed thresholds
            self.stages = self._create_default_cascade()
            print("[Cascade] Initialized with default cascade")

    def _create_default_cascade(self) -> List[CascadeStage]:
        """Create default cascade: all models with threshold 0.8."""
        stages = []
        for i, model in enumerate(self.model_pool):
            # Last model has threshold 0 (always accepts)
            threshold = 0.8 if i < len(self.model_pool) - 1 else 0.0
            cost = i + 1  # Simple cost model

            stages.append(CascadeStage(
                model=model,
                confidence_threshold=threshold,
                cost=cost
            ))

        return stages

    def route(
        self,
        prompt: str,
        oracle_confidence_fn: Optional[callable] = None,
        max_stages: Optional[int] = None
    ) -> Tuple[str, int, List[str]]:
        """
        Route through cascade until confidence met.

        Args:
            prompt: Input prompt
            oracle_confidence_fn: Calibrated function(prompt, model) -> confidence
            max_stages: Maximum cascade depth (None = all stages)

        Returns:
            (selected_model, stage_index, visited_models)
        """
        if max_stages is None:
            max_stages = len(self.stages)

        visited = []

        for i, stage in enumerate(self.stages[:max_stages]):
            visited.append(stage.model)

            # Get confidence for this stage
            if oracle_confidence_fn is None:
                raise ValueError(
                    "Cascade-Routing-adapted requires calibrated per-stage confidence"
                )
            confidence = float(oracle_confidence_fn(prompt, stage.model))

            # Check if confidence meets threshold
            if confidence >= stage.confidence_threshold or i == len(self.stages) - 1:
                return stage.model, i, visited

        # Fallback: return last stage
        last_stage = self.stages[min(max_stages, len(self.stages)) - 1]
        return last_stage.model, len(visited) - 1, visited

    def estimate_expected_cost(
        self,
        confidence_distribution: List[float]
    ) -> float:
        """
        Estimate expected cost given confidence distribution.

        Args:
            confidence_distribution: [P(conf at stage i), ...] for each stage

        Returns:
            expected_cost: Weighted average cost
        """
        total_cost = 0.0

        for i, stage in enumerate(self.stages):
            # Cost incurred if reaching this stage
            stage_prob = confidence_distribution[i] if i < len(confidence_distribution) else 0.0
            total_cost += stage_prob * stage.cost

        return total_cost

    def optimize_thresholds(
        self,
        validation_data: List[Tuple[str, List[float], bool]],
        target_accuracy: float = 0.95
    ):
        """
        Optimize confidence thresholds via grid search.

        Args:
            validation_data: [(prompt, [conf_at_stage_i], ground_truth_correct), ...]
            target_accuracy: Minimum acceptable accuracy
        """
        print(f"[Cascade] Optimizing thresholds for {len(validation_data)} samples...")

        # Grid search over thresholds
        threshold_candidates = [0.5, 0.6, 0.7, 0.8, 0.9]

        best_thresholds = [stage.confidence_threshold for stage in self.stages]
        best_cost = float('inf')

        # For each stage (except last)
        for stage_idx in range(len(self.stages) - 1):
            stage_best_threshold = best_thresholds[stage_idx]
            stage_best_cost = best_cost

            for threshold in threshold_candidates:
                # Try this threshold
                test_thresholds = best_thresholds.copy()
                test_thresholds[stage_idx] = threshold

                # Simulate on validation data
                total_cost = 0.0
                correct = 0

                for prompt, confidences, is_correct in validation_data:
                    # Find first stage that accepts
                    for i in range(len(self.stages)):
                        conf = confidences[i] if i < len(confidences) else 0.0

                        if conf >= test_thresholds[i] or i == len(self.stages) - 1:
                            total_cost += self.stages[i].cost
                            if is_correct:
                                correct += 1
                            break

                accuracy = correct / len(validation_data)
                avg_cost = total_cost / len(validation_data)

                # Check if meets target accuracy
                if accuracy >= target_accuracy and avg_cost < stage_best_cost:
                    stage_best_threshold = threshold
                    stage_best_cost = avg_cost

            # Update best thresholds
            best_thresholds[stage_idx] = stage_best_threshold
            best_cost = stage_best_cost

        # Apply optimized thresholds
        for i, stage in enumerate(self.stages):
            if i < len(best_thresholds):
                stage.confidence_threshold = best_thresholds[i]

        print(f"[Cascade] Optimized thresholds: {best_thresholds}")
        print(f"[Cascade] Expected cost: {best_cost:.2f}")

    def save_config(self, path: Path):
        """Save cascade configuration to JSON."""
        data = {
            "stages": [
                {
                    "model": stage.model,
                    "confidence_threshold": stage.confidence_threshold,
                    "cost": stage.cost
                }
                for stage in self.stages
            ]
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"[Cascade] Saved config to {path}")

    def _load_config(self, path: Path) -> List[CascadeStage]:
        """Load cascade configuration from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)

        stages = []
        for stage_data in data["stages"]:
            stages.append(CascadeStage(
                model=stage_data["model"],
                confidence_threshold=stage_data["confidence_threshold"],
                cost=stage_data.get("cost", 0.0)
            ))

        return stages


def main():
    """Test Cascade router."""
    print("[Test] Cascade Router")

    model_pool = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B",
        "Qwen/Qwen2.5-8B"
    ]

    router = CascadeRouter(model_pool=model_pool)

    print("\n  Cascade stages:")
    for i, stage in enumerate(router.stages):
        print(f"    Stage {i}: {stage.model}")
        print(f"      Threshold: {stage.confidence_threshold:.2f}")
        print(f"      Cost: {stage.cost:.1f}")

    # Test routing with oracle confidence
    def oracle_fn(prompt: str, model: str) -> float:
        # Simple oracle: confidence increases with model size
        idx = model_pool.index(model)
        base_conf = (idx + 1) / len(model_pool)
        return base_conf

    test_prompt = "Prove that sqrt(2) is irrational"

    selected, stage_idx, visited = router.route(
        test_prompt,
        oracle_confidence_fn=oracle_fn
    )

    print(f"\n  Test prompt: {test_prompt}")
    print(f"  Visited stages: {' → '.join(visited)}")
    print(f"  Selected: {selected} (stage {stage_idx})")

    # Test multiple routings
    print("\n  Running 10 cascade routings...")
    stage_counts = [0] * len(router.stages)

    for _ in range(10):
        _, stage_idx, _ = router.route("Test", oracle_confidence_fn=oracle_fn)
        stage_counts[stage_idx] += 1

    print("  Exit stage distribution:")
    for i, count in enumerate(stage_counts):
        print(f"    Stage {i}: {count} exits")

    print("\n[Test] Cascade router OK!")


if __name__ == "__main__":
    main()
