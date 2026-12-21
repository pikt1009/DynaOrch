"""Checkpoint helpers for constrained GRPO routing."""

from __future__ import annotations

from pathlib import Path

import torch

from .grpo import GRPORouter


def save_router(router: GRPORouter, path: Path, candidate_registry_hash: str) -> None:
    if not candidate_registry_hash:
        raise ValueError("candidate_registry_hash is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": "1.0",
            "policy": router.policy_net.state_dict(),
            "reference": router.reference_net.state_dict(),
            "candidate_registry_hash": candidate_registry_hash,
        },
        path,
    )


def load_router(router: GRPORouter, path: Path, candidate_registry_hash: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("candidate_registry_hash") != candidate_registry_hash:
        raise ValueError("Router checkpoint candidate registry does not match")
    router.policy_net.load_state_dict(checkpoint["policy"])
    router.reference_net.load_state_dict(checkpoint["reference"])
