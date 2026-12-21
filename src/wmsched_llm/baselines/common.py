"""Shared deterministic interfaces for adapted routing baselines."""

from __future__ import annotations

import hashlib
import math

import torch


ADAPTED_METHOD_NAMES = {
    "routellm": "RouteLLM-adapted",
    "irt": "IRT-Router-adapted",
    "mixllm": "MixLLM-adapted",
    "best": "BEST-Route-adapted",
    "cascade": "Cascade-Routing-adapted",
    "milp": "Hetero-MILP-adapted",
}


class HashingTextEncoder:
    """Deterministic offline encoder for fitting tests, never a learned semantic claim."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def encode(self, text: str, convert_to_tensor: bool = True) -> torch.Tensor:
        vector = torch.zeros(self.dimension, dtype=torch.float32)
        tokens = text.lower().split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = torch.linalg.vector_norm(vector)
        return vector / norm if norm > 0 else vector


def require_checkpoint(path, method_name: str) -> None:
    if path is None or not path.is_file():
        raise FileNotFoundError(f"{method_name} evaluation requires a trained checkpoint")
