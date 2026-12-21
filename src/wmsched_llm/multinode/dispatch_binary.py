"""Portable frozen binary controller: restore bytes, not seeded random weights."""
from pathlib import Path

import torch

from .alignment import _plain, file_hash
from .probe_risk_grpo import actor_for
from .session import digest


PROTOCOL = "dispatch_frozen_binary_v1"


def export_binary(data, warmstart, output, *, hidden_dim=64):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Never overwrite frozen binary weights")
    saved = torch.load(warmstart, weights_only=True, map_location="cpu")
    config = dict(seed=saved["config"]["seed"], hidden_dim=hidden_dim)
    actor = actor_for(data, config, "cpu")
    state = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}
    fingerprint = digest(_plain(state))
    if fingerprint != saved["binary_sha256"]:
        raise ValueError("Local binary reconstruction does not match reviewed warmstart")
    payload = dict(protocol=PROTOCOL, config=config, router=state,
        binary_sha256=fingerprint, warmstart_sha256=file_hash(warmstart),
        state_dim=len(data["state_names"]) + 3 * len(data["actions"]) + 3)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return payload


def load_binary(data, warmstart, saved, device):
    path = Path(warmstart).with_name("binary.pt")
    if not path.is_file():
        raise FileNotFoundError("Missing portable frozen controller; install dispatch_binary_fix_20261028: " + str(path))
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("protocol") != PROTOCOL or digest(_plain(payload.get("router"))) != saved["binary_sha256"]:
        raise ValueError("Frozen binary checkpoint integrity mismatch")
    if (payload.get("binary_sha256") != saved["binary_sha256"] or
            payload.get("warmstart_sha256") != file_hash(warmstart) or
            payload.get("config", {}).get("seed") != saved["config"]["seed"] or
            payload.get("state_dim") != len(data["state_names"]) + 3 * len(data["actions"]) + 3):
        raise ValueError("Frozen binary warmstart/schema binding mismatch")
    actor = actor_for(data, payload["config"], "cpu")
    actor.load_state_dict(payload["router"], strict=True)
    actor = actor.to(device).eval().requires_grad_(False)
    if digest(_plain(actor.state_dict())) != saved["binary_sha256"]:
        raise ValueError("Frozen binary device-transfer integrity mismatch")
    return actor
