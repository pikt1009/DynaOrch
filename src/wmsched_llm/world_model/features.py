"""Deterministic state/action feature contracts for the world model."""

from __future__ import annotations

import torch


class RunningNormalizer:
    def __init__(self, dimension: int, epsilon: float = 1e-6):
        self.dimension = dimension
        self.epsilon = epsilon
        self.mean = torch.zeros(dimension)
        self.std = torch.ones(dimension)

    def fit(self, values: torch.Tensor) -> "RunningNormalizer":
        if values.ndim != 2 or values.shape[1] != self.dimension:
            raise ValueError("Normalizer input dimension mismatch")
        self.mean = values.mean(0).detach().cpu()
        self.std = values.std(0, unbiased=False).clamp_min(self.epsilon).detach().cpu()
        return self

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean.to(values.device)) / self.std.to(values.device)

    def state_dict(self) -> dict:
        return {"dimension": self.dimension, "mean": self.mean, "std": self.std}


def one_hot_actions(indices: torch.Tensor, action_dim: int) -> torch.Tensor:
    if torch.any(indices < 0) or torch.any(indices >= action_dim):
        raise ValueError("Action index outside candidate registry")
    return torch.nn.functional.one_hot(indices.long(), action_dim).float()
