"""BEST-Route baseline (ICML 2025).

Bayesian Exploration-Exploitation Scheduling for LLM routing.
Paper: "BEST-Route: Balancing Exploration and Exploitation in LLM Routing"

Key concepts:
- Thompson Sampling for model selection
- Bayesian updates based on observed outcomes
- Balances exploration (uncertain models) with exploitation (high-reward models)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class BayesianModelStats:
    """Bayesian statistics for a model."""
    alpha: float  # Success count (Beta prior)
    beta: float   # Failure count (Beta prior)
    total_trials: int
    last_updated: float


class BESTRouter:
    """BEST-Route using Thompson Sampling."""

    def __init__(
        self,
        model_pool: List[str],
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        stats_path: Optional[Path] = None,
        seed: int = 0,
    ):
        """
        Args:
            model_pool: List of model identifiers
            prior_alpha: Prior success count (Beta distribution)
            prior_beta: Prior failure count (Beta distribution)
            stats_path: Path to saved statistics
        """
        self.model_pool = model_pool
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.rng = np.random.default_rng(seed)

        # Initialize or load statistics
        if stats_path and stats_path.exists():
            self.stats = self._load_stats(stats_path)
            print(f"[BEST-Route] Loaded stats from {stats_path}")
        else:
            self.stats = {
                model: BayesianModelStats(
                    alpha=prior_alpha,
                    beta=prior_beta,
                    total_trials=0,
                    last_updated=0.0
                )
                for model in model_pool
            }
            print("[BEST-Route] Initialized with uniform priors")

    def sample_quality(self, model: str) -> float:
        """
        Sample expected quality from Beta distribution.

        Uses Thompson Sampling: sample θ ~ Beta(α, β)

        Args:
            model: Model identifier

        Returns:
            sampled_quality: Quality sample from posterior
        """
        if model not in self.stats:
            raise ValueError(f"Model {model} not in pool")

        stats = self.stats[model]
        sampled = self.rng.beta(stats.alpha, stats.beta)
        return sampled

    def route(
        self,
        prompt: str,
        candidate_models: Optional[List[str]] = None,
        cost_weights: Optional[Dict[str, float]] = None,
        exploration_bonus: float = 0.0
    ) -> str:
        """
        Route using Thompson Sampling.

        Args:
            prompt: Input prompt (not used in vanilla Thompson Sampling)
            candidate_models: Subset of model_pool
            cost_weights: {model: cost_multiplier}
            exploration_bonus: Bonus for under-explored models

        Returns:
            selected_model: Model identifier
        """
        candidates = candidate_models if candidate_models else self.model_pool

        if not cost_weights:
            cost_weights = {m: 0.0 for m in candidates}

        best_model = None
        best_score = -float('inf')

        for model in candidates:
            # Sample quality
            sampled_quality = self.sample_quality(model)

            # Add exploration bonus (favor less-tried models)
            if exploration_bonus > 0:
                trials = self.stats[model].total_trials
                bonus = exploration_bonus / np.sqrt(trials + 1)
                sampled_quality += bonus

            # Subtract cost
            cost = cost_weights.get(model, 0.0)
            score = sampled_quality - cost

            if score > best_score:
                best_score = score
                best_model = model

        return best_model

    def update(
        self,
        model: str,
        success: bool,
        timestamp: Optional[float] = None
    ):
        """
        Update Bayesian statistics based on outcome.

        Args:
            model: Model identifier
            success: True if request succeeded, False otherwise
            timestamp: Time of observation (optional)
        """
        if model not in self.stats:
            raise ValueError(f"Model {model} not in pool")

        stats = self.stats[model]

        # Bayesian update: posterior = prior + observations
        if success:
            stats.alpha += 1.0
        else:
            stats.beta += 1.0

        stats.total_trials += 1

        if timestamp:
            stats.last_updated = timestamp

    def get_posterior_mean(self, model: str) -> float:
        """
        Get posterior mean quality estimate.

        Mean of Beta(α, β) = α / (α + β)

        Args:
            model: Model identifier

        Returns:
            mean_quality: Posterior mean
        """
        stats = self.stats[model]
        return stats.alpha / (stats.alpha + stats.beta)

    def get_posterior_variance(self, model: str) -> float:
        """
        Get posterior variance (uncertainty).

        Var of Beta(α, β) = (α * β) / [(α + β)^2 * (α + β + 1)]

        Args:
            model: Model identifier

        Returns:
            variance: Posterior variance
        """
        stats = self.stats[model]
        a = stats.alpha
        b = stats.beta
        variance = (a * b) / ((a + b) ** 2 * (a + b + 1))
        return variance

    def get_model_stats(self) -> Dict[str, Dict]:
        """
        Get summary statistics for all models.

        Returns:
            stats_summary: {model: {mean, variance, trials}}
        """
        summary = {}
        for model in self.model_pool:
            summary[model] = {
                "posterior_mean": self.get_posterior_mean(model),
                "posterior_variance": self.get_posterior_variance(model),
                "total_trials": self.stats[model].total_trials,
                "alpha": self.stats[model].alpha,
                "beta": self.stats[model].beta
            }
        return summary

    def save_stats(self, path: Path):
        """Save statistics to JSON."""
        data = {
            model: {
                "alpha": stats.alpha,
                "beta": stats.beta,
                "total_trials": stats.total_trials,
                "last_updated": stats.last_updated
            }
            for model, stats in self.stats.items()
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"[BEST-Route] Saved stats to {path}")

    def _load_stats(self, path: Path) -> Dict[str, BayesianModelStats]:
        """Load statistics from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)

        stats = {}
        for model, values in data.items():
            stats[model] = BayesianModelStats(
                alpha=values["alpha"],
                beta=values["beta"],
                total_trials=values["total_trials"],
                last_updated=values["last_updated"]
            )

        return stats


def main():
    """Test BEST-Route router."""
    print("[Test] BEST-Route Router")

    model_pool = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B",
        "Qwen/Qwen2.5-8B"
    ]

    router = BESTRouter(
        model_pool=model_pool,
        prior_alpha=1.0,
        prior_beta=1.0
    )

    print("\n  Initial posterior means:")
    for model in model_pool:
        mean = router.get_posterior_mean(model)
        print(f"    {model}: {mean:.3f}")

    # Simulate routing and updates
    print("\n  Simulating 10 routing decisions...")
    for i in range(10):
        test_prompt = f"Test prompt {i}"
        selected = router.route(test_prompt, candidate_models=model_pool)

        # Simulate outcome (higher models more likely to succeed)
        model_idx = model_pool.index(selected)
        success_prob = (model_idx + 1) / len(model_pool)
        success = success_prob >= 0.5

        # Update
        router.update(selected, success)

        print(f"    Round {i+1}: {selected} -> {'✓' if success else '✗'}")

    # Show final statistics
    print("\n  Final statistics:")
    stats = router.get_model_stats()
    for model, values in stats.items():
        print(f"    {model}:")
        print(f"      Mean: {values['posterior_mean']:.3f}")
        print(f"      Variance: {values['posterior_variance']:.4f}")
        print(f"      Trials: {values['total_trials']}")

    print("\n[Test] BEST-Route router OK!")


if __name__ == "__main__":
    main()
