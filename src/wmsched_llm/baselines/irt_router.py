"""IRT-Router baseline (ACL 2025).

Item Response Theory (IRT) for LLM routing.
Paper: "Item Response Theory for LLM Routing"

Key concepts:
- Treat prompts as "items" with difficulty θ
- Treat models as "test-takers" with ability β
- P(correct | prompt, model) = sigmoid(β - θ)
- Learn θ and β from historical data
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path


@dataclass
class IRTParameters:
    """IRT parameters for prompts and models."""
    prompt_difficulties: Dict[str, float]  # θ: prompt difficulty
    model_abilities: Dict[str, float]      # β: model ability
    model_discrimination: Dict[str, float]  # α: discrimination parameter


class IRTRouter:
    """IRT-based router using 2PL model."""

    def __init__(
        self,
        model_pool: List[str],
        parameters_path: Optional[Path] = None
    ):
        """
        Args:
            model_pool: List of model identifiers
            parameters_path: Path to saved IRT parameters
        """
        self.model_pool = model_pool

        # Initialize or load parameters
        if parameters_path and parameters_path.exists():
            self.parameters = self._load_parameters(parameters_path)
            print(f"[IRT-Router] Loaded parameters from {parameters_path}")
        else:
            # Default initialization
            self.parameters = IRTParameters(
                prompt_difficulties={},
                model_abilities={m: 0.0 for m in model_pool},
                model_discrimination={m: 1.0 for m in model_pool}
            )
            print("[IRT-Router] Initialized with default parameters")

    def estimate_prompt_difficulty(
        self,
        prompt: str,
        use_embedding: bool = True
    ) -> float:
        """
        Estimate difficulty θ for unseen prompt.

        Two approaches:
        1. Embedding-based regression (if trained)
        2. Average difficulty (fallback)

        Args:
            prompt: Input prompt
            use_embedding: Use embedding-based estimation

        Returns:
            difficulty: θ value
        """
        # Check cache first
        if prompt in self.parameters.prompt_difficulties:
            return self.parameters.prompt_difficulties[prompt]

        # Fallback: use mean difficulty
        if self.parameters.prompt_difficulties:
            mean_difficulty = np.mean(list(self.parameters.prompt_difficulties.values()))
        else:
            mean_difficulty = 0.0  # Neutral difficulty

        return mean_difficulty

    def predict_success_probability(
        self,
        prompt: str,
        model: str
    ) -> float:
        """
        Predict P(success | prompt, model) using 2PL IRT.

        Formula: P = 1 / (1 + exp(-α * (β - θ)))

        Args:
            prompt: Input prompt
            model: Model identifier

        Returns:
            probability: Success probability
        """
        if model not in self.model_pool:
            raise ValueError(f"Model {model} not in pool")

        # Get parameters
        theta = self.estimate_prompt_difficulty(prompt)
        beta = self.parameters.model_abilities[model]
        alpha = self.parameters.model_discrimination[model]

        # 2PL formula
        z = alpha * (beta - theta)
        prob = 1.0 / (1.0 + np.exp(-z))

        return prob

    def route(
        self,
        prompt: str,
        candidate_models: Optional[List[str]] = None,
        cost_weights: Optional[Dict[str, float]] = None,
        min_success_threshold: float = 0.0
    ) -> str:
        """
        Route to model with highest expected utility.

        Utility = P(success) - cost_weight * cost

        Args:
            prompt: Input prompt
            candidate_models: Subset of model_pool
            cost_weights: {model: cost_multiplier}
            min_success_threshold: Minimum P(success) required

        Returns:
            selected_model: Model identifier
        """
        candidates = candidate_models if candidate_models else self.model_pool

        if not cost_weights:
            cost_weights = {m: 0.0 for m in candidates}

        best_model = None
        best_utility = -float('inf')

        for model in candidates:
            prob_success = self.predict_success_probability(prompt, model)

            # Filter by threshold
            if prob_success < min_success_threshold:
                continue

            # Compute utility
            cost = cost_weights.get(model, 0.0)
            utility = prob_success - cost

            if utility > best_utility:
                best_utility = utility
                best_model = model

        if best_model is None:
            # Fallback: highest probability
            best_model = max(
                candidates,
                key=lambda m: self.predict_success_probability(prompt, m)
            )

        return best_model

    def fit_parameters(
        self,
        training_data: List[Tuple[str, str, bool]],
        num_iterations: int = 100,
        learning_rate: float = 0.01
    ):
        """
        Fit IRT parameters using EM or gradient descent.

        Args:
            training_data: [(prompt, model, success_binary), ...]
            num_iterations: Number of optimization iterations
            learning_rate: Learning rate for gradient descent
        """
        # Extract unique prompts and models
        unique_prompts = list(set(d[0] for d in training_data))
        unique_models = list(self.model_pool)

        # Initialize parameters
        theta = {p: 0.0 for p in unique_prompts}  # Prompt difficulties
        beta = {m: 0.0 for m in unique_models}    # Model abilities
        alpha = {m: 1.0 for m in unique_models}   # Discrimination

        # Gradient descent
        for iteration in range(num_iterations):
            total_loss = 0.0

            for prompt, model, success in training_data:
                # Predict
                z = alpha[model] * (beta[model] - theta[prompt])
                pred_prob = 1.0 / (1.0 + np.exp(-z))

                # Loss: negative log likelihood
                y = 1.0 if success else 0.0
                loss = -y * np.log(pred_prob + 1e-8) - (1 - y) * np.log(1 - pred_prob + 1e-8)
                total_loss += loss

                # Gradient
                error = pred_prob - y

                # Update parameters
                theta[prompt] -= learning_rate * error * (-alpha[model])
                beta[model] -= learning_rate * error * alpha[model]
                alpha[model] -= learning_rate * error * (beta[model] - theta[prompt])

                # Clip discrimination to be positive
                alpha[model] = max(alpha[model], 0.1)

            if (iteration + 1) % 10 == 0:
                avg_loss = total_loss / len(training_data)
                print(f"  Iteration {iteration + 1}/{num_iterations}, Loss: {avg_loss:.4f}")

        # Store fitted parameters
        self.parameters.prompt_difficulties = theta
        self.parameters.model_abilities = beta
        self.parameters.model_discrimination = alpha

        print(f"[IRT-Router] Fitted parameters:")
        print(f"  Model abilities (β): {beta}")
        print(f"  Model discrimination (α): {alpha}")

    def save_parameters(self, path: Path):
        """Save IRT parameters to file."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.parameters, f)
        print(f"[IRT-Router] Saved parameters to {path}")

    def _load_parameters(self, path: Path) -> IRTParameters:
        """Load IRT parameters from file."""
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)


def main():
    """Test IRT-Router."""
    print("[Test] IRT-Router")

    model_pool = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B",
        "Qwen/Qwen2.5-8B"
    ]

    router = IRTRouter(model_pool=model_pool)

    # Synthetic training data
    # Format: (prompt, model, success)
    training_data = [
        ("What is 2+2?", "Qwen/Qwen2.5-0.5B", True),
        ("What is 2+2?", "Qwen/Qwen2.5-1.5B", True),
        ("Solve x^2 - 5x + 6 = 0", "Qwen/Qwen2.5-0.5B", False),
        ("Solve x^2 - 5x + 6 = 0", "Qwen/Qwen2.5-1.5B", True),
        ("Solve x^2 - 5x + 6 = 0", "Qwen/Qwen2.5-4B", True),
        ("Prove Fermat's Last Theorem", "Qwen/Qwen2.5-4B", False),
        ("Prove Fermat's Last Theorem", "Qwen/Qwen2.5-8B", False),
    ]

    print("\n  Fitting IRT parameters...")
    router.fit_parameters(training_data, num_iterations=50, learning_rate=0.1)

    # Test routing
    test_prompt = "What is 15 * 24?"
    selected = router.route(test_prompt, candidate_models=model_pool)

    print(f"\n  Test prompt: {test_prompt}")
    print(f"  Selected model: {selected}")

    # Show probabilities for all models
    print("\n  Success probabilities:")
    for model in model_pool:
        prob = router.predict_success_probability(test_prompt, model)
        print(f"    {model}: {prob:.3f}")

    print("\n[Test] IRT-Router OK!")


if __name__ == "__main__":
    main()
