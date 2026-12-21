"""Feature contract and independent ordinal model for diagnostic probes."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


PROBE_STATISTIC_NAMES = (
    "mean_normalized_entropy",
    "mean_confidence",
    "token_ratio",
)

FEATURE_SCHEMA = (
    "prompt_embedding",
    "stage1_probabilities",
    "prefix_embedding",
    *PROBE_STATISTIC_NAMES,
    "task_type",
    "input_length",
    "output_length",
)


def _matrix(name: str, value: torch.Tensor, columns: int | None = None) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional tensor")
    if columns is not None and value.shape[1] != columns:
        raise ValueError(f"{name} must have {columns} columns")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


def build_probe_features(
    prompt_embedding: torch.Tensor,
    stage1_probabilities: torch.Tensor,
    prefix_embedding: torch.Tensor,
    probe_statistics: Mapping[str, torch.Tensor],
    task_type: torch.Tensor,
    input_length: torch.Tensor,
    output_length: torch.Tensor,
) -> torch.Tensor:
    """Concatenate Stage-2 features in the persisted schema order."""
    prompt_embedding = _matrix("prompt_embedding", prompt_embedding)
    stage1_probabilities = _matrix(
        "stage1_probabilities", stage1_probabilities, 5
    )
    if ((stage1_probabilities < 0) | (stage1_probabilities > 1)).any():
        raise ValueError("stage1_probabilities must lie in [0, 1]")
    if not torch.allclose(
        stage1_probabilities.sum(dim=1),
        torch.ones(stage1_probabilities.shape[0], device=stage1_probabilities.device),
        atol=1e-4,
    ):
        raise ValueError("stage1_probabilities must sum to one")
    prefix_embedding = _matrix("prefix_embedding", prefix_embedding)
    task_type = _matrix("task_type", task_type, 1)
    input_length = _matrix("input_length", input_length, 1)
    output_length = _matrix("output_length", output_length, 1)

    tensors = [prompt_embedding, stage1_probabilities, prefix_embedding]
    for name in PROBE_STATISTIC_NAMES:
        if name not in probe_statistics:
            raise ValueError(f"probe_statistics is missing {name}")
        tensors.append(_matrix(name, probe_statistics[name], 1))
    tensors.extend([task_type, input_length, output_length])

    batch_sizes = {tensor.shape[0] for tensor in tensors}
    if len(batch_sizes) != 1:
        raise ValueError("all Stage-2 features must have the same batch size")
    embedding_dims = {prompt_embedding.shape[1], prefix_embedding.shape[1]}
    if len(embedding_dims) != 1:
        raise ValueError("prompt and prefix embedding dimensions must match")

    reference = prompt_embedding
    tensors = [
        tensor.to(device=reference.device, dtype=reference.dtype) for tensor in tensors
    ]
    features = torch.cat(tensors, dim=1)
    if not torch.isfinite(features).all():
        raise ValueError("Stage-2 features must contain only finite values")
    return features


class ProbeOrdinalDifficultyClassifier(nn.Module):
    """Independent cumulative-link MLP for the five ordered difficulty classes."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dims: Sequence[int] = (512, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if any(int(width) <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims must be positive")
        self.embedding_dim = int(embedding_dim)
        self.input_dim = 2 * self.embedding_dim + 11

        layers: list[nn.Module] = []
        width = self.input_dim
        for hidden_dim in hidden_dims:
            hidden_dim = int(hidden_dim)
            layers.extend(
                [nn.Linear(width, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            )
            width = hidden_dim
        self.features = nn.Sequential(*layers)
        self.score = nn.Linear(width, 1, bias=False)
        self.threshold_start = nn.Parameter(torch.tensor(-1.5))
        initial_delta = math.log(math.expm1(1.0))
        self.threshold_deltas = nn.Parameter(torch.full((3,), initial_delta))

    def ordered_thresholds(self) -> torch.Tensor:
        deltas = F.softplus(self.threshold_deltas)
        return torch.cat(
            (
                self.threshold_start.reshape(1),
                self.threshold_start + torch.cumsum(deltas, dim=0),
            )
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("Stage-2 features must be a two-dimensional tensor")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"Stage-2 feature dimension must be {self.input_dim}, "
                f"got {features.shape[1]}"
            )
        if not torch.isfinite(features).all():
            raise ValueError("Stage-2 features must contain only finite values")
        score = self.score(self.features(features))
        return score - self.ordered_thresholds().unsqueeze(0)


class ProbeCategoricalDifficultyClassifier(nn.Module):
    """Task-conditioned five-class probe model; bot has no ordinal position."""

    def __init__(self, embedding_dim: int, hidden_dims: Sequence[int] = (128, 32),
                 dropout: float = 0.2):
        super().__init__()
        if embedding_dim <= 0 or any(int(width) <= 0 for width in hidden_dims):
            raise ValueError("Stage-2 model dimensions must be positive")
        self.input_dim = 2 * int(embedding_dim) + 11
        self.register_buffer("feature_mean", torch.zeros(self.input_dim))
        self.register_buffer("feature_scale", torch.ones(self.input_dim))
        layers = []
        width = self.input_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(width, int(hidden)), nn.ReLU(), nn.Dropout(dropout)])
            width = int(hidden)
        self.features = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(width, 5) for _ in range(2)])

    def _task_codes(self, features):
        _matrix("Stage-2 features", features, self.input_dim)
        codes = features[:, -3]
        if not ((codes == 0) | (codes == 1)).all():
            raise ValueError("Stage-2 task codes must be math (0) or code (1)")
        return codes.long()

    def fit_normalization(self, train_features):
        self._task_codes(train_features)
        if len(train_features) == 0:
            raise ValueError("Stage-2 normalization requires training requests")
        with torch.no_grad():
            self.feature_mean.copy_(train_features.mean(0))
            self.feature_scale.copy_(train_features.std(0, unbiased=False).clamp_min(0.01))

    def forward(self, features):
        codes = self._task_codes(features)
        if (not torch.isfinite(self.feature_mean).all() or not torch.isfinite(self.feature_scale).all()
                or (self.feature_scale <= 0).any()):
            raise ValueError("Stage-2 feature scales must be finite and positive")
        hidden = self.features((features - self.feature_mean) / self.feature_scale)
        logits = torch.stack([head(hidden) for head in self.heads], dim=1)
        return logits[torch.arange(len(features), device=features.device), codes]


def ordinal_logits_to_class_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Convert four cumulative logits into five normalized class probabilities."""
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError("ordinal logits must have shape (batch, 4)")
    if not torch.isfinite(logits).all():
        raise ValueError("ordinal logits must contain only finite values")
    cumulative = torch.cummin(torch.sigmoid(logits), dim=1).values
    probabilities = torch.cat(
        (
            1.0 - cumulative[:, :1],
            cumulative[:, :-1] - cumulative[:, 1:],
            cumulative[:, -1:],
        ),
        dim=1,
    ).clamp_min(0.0)
    return probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)
