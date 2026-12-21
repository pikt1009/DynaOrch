"""Opt-in full legal dispatch; probing stays with the frozen binary controller."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .probe_risk_grpo import RiskController
from .probe_risk_runtime import risk_rollout
from .routing import policy_features
from ..routing.grpo import GRPORouter


PROTOCOL = "full_legal_dispatch_grpo_v1"
FEATURES = "normalized_telemetry_causal_forecast_proposed_onehot_v1"


def dispatch_actor(data, config, device):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    torch.manual_seed(config["seed"])
    count = len(data["actions"])
    actor = GRPORouter(len(data["state_names"]) + 4 * count, count,
        hidden_dim=config["hidden_dim"], residual_scale=2., kl_coef=.01).to(device)
    torch.nn.init.zeros_(actor.policy_net[-1].weight)
    torch.nn.init.zeros_(actor.policy_net[-1].bias)
    actor.reference_net.load_state_dict(actor.policy_net.state_dict())
    return actor


class DispatchController:
    def __init__(self, actor, normalizer, *, forced=None):
        self.actor, self.normalizer, self.forced = actor, normalizer, forced
        self.device = next(actor.parameters()).device
        self.entries = []
        self.matched = 0

    def choose(self, session, forecast, *, proposed_action, episode, step):
        allowed = session.mask()
        count = len(allowed)
        if not allowed[proposed_action]:
            raise ValueError("Frozen proposed dispatch is masked")
        state = policy_features(session.state(), forecast, self.normalizer, method="rssm")
        onehot = F.one_hot(torch.tensor([proposed_action]), count).to(state.dtype)
        features = torch.cat((state, onehot), -1).to(self.device)
        mask = allowed[None].to(self.device).float()
        task = session.env.episode["datasets"][step]
        strength = getattr(self.actor, "anchor_strength", {}).get(task, 1.)
        bias = onehot.to(self.device) * strength
        self.actor.eval()
        with torch.no_grad():
            logits = self.actor(features, mask, logit_bias=bias)
            action = int(logits.argmax(-1).item())
        if self.forced is not None and (episode, step) == tuple(self.forced["target"]):
            action = self.forced["action"]
            if type(action) is not int or not 0 <= action < count or not allowed[action]:
                raise ValueError("Forced dispatch violates authorization/residency mask")
            self.matched += 1
        self.entries.append(dict(states=features.detach(), action_masks=mask,
            logit_bias=bias, actions=torch.tensor([action], device=self.device),
            episode=episode, step=step, task=session.env.episode["datasets"][step],
            request_id=session.env.episode["request_ids"][step], proposed_action=proposed_action,
            legal=allowed.nonzero().flatten().tolist(),
            legal_nodes=sorted({session.actions[a].get("node_index", -1) for a in allowed.nonzero().flatten().tolist()}),
            probe_completed=step in session.env.probed))
        return action


def rollout(data, predictor, scorer, cutoffs, normalizer, actor, binary, *, episodes=None,
        forced=None, candidate=2):
    controller = DispatchController(actor, normalizer, forced=forced)
    binary_controller = RiskController(binary, normalizer, sampling=False, seed=0, epsilon=0.)
    rows = risk_rollout(data, data["episodes"]["train"] if episodes is None else episodes,
        predictor, scorer, cutoffs, controller=binary_controller, dispatch_controller=controller,
        candidate=candidate)
    if forced is not None and controller.matched != 1:
        raise ValueError("Forced dispatch target was not reached exactly once")
    return rows, controller
