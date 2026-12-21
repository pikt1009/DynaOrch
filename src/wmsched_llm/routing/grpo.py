"""GRPO (Group Relative Policy Optimization) router."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np
import copy


class GRPORouter(nn.Module):
    """GRPO router for candidate selection."""

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 32,
        hidden_dim: int = 256,
        clip_ratio: float = 0.2,
        kl_coef: float = 0.01,
        residual_scale: float | None = None,
        policy_temperature: float = 1.,
    ):
        super().__init__()
        self.clip_ratio = clip_ratio
        self.kl_coef = kl_coef
        if residual_scale is not None and (type(residual_scale) not in (int, float)
                or not np.isfinite(residual_scale) or residual_scale <= 0):
            raise ValueError('residual_scale must be positive and finite')
        self.residual_scale = residual_scale
        if type(policy_temperature) not in (int, float) or not np.isfinite(policy_temperature) or policy_temperature <= 0:
            raise ValueError('policy_temperature must be positive and finite')
        self.policy_temperature = policy_temperature

        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.reference_net = copy.deepcopy(self.policy_net)
        self.reference_net.requires_grad_(False)

    def forward(self, state: torch.Tensor, action_mask: torch.Tensor,
                logit_bias: torch.Tensor | None = None,
                exploration_epsilon: float = 0.) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: (batch, state_dim)
            action_mask: (batch, action_dim) - 1 for allowed, 0 for forbidden

        Returns:
            action_logits: (batch, action_dim)
        """
        logits = self._residual_logits(self.policy_net(state))
        if action_mask.shape != logits.shape or not (action_mask > 0).any(dim=-1).all():
            raise ValueError('Each policy row requires at least one allowed candidate')
        if logit_bias is not None:
            if logit_bias.shape != logits.shape or not torch.isfinite(logit_bias).all():
                raise ValueError('Forecast bias must be finite and match policy logits')
            logits = logits + logit_bias.detach()
        if self.policy_temperature != 1.:
            logits = logits/self.policy_temperature

        # Apply action mask (set forbidden actions to -inf)
        masked_logits = logits.masked_fill(action_mask == 0, float('-inf'))

        return self._exploration_logits(masked_logits, action_mask, exploration_epsilon)

    def _residual_logits(self, logits):
        return logits if self.residual_scale is None else self.residual_scale*torch.tanh(logits)

    @staticmethod
    def _exploration_logits(logits, action_mask, epsilon):
        if not np.isfinite(epsilon) or not 0 <= epsilon < 1:
            raise ValueError('Exploration epsilon must be in [0, 1)')
        if epsilon == 0:
            return logits
        allowed = (action_mask > 0).to(logits.dtype)
        uniform = allowed / allowed.sum(-1, keepdim=True)
        probabilities = (1 - epsilon) * logits.softmax(-1) + epsilon * uniform
        # Clamp before log to avoid NaN gradients on forbidden zero-probability arms.
        return probabilities.clamp_min(torch.finfo(logits.dtype).tiny).log().masked_fill(
            action_mask == 0, float('-inf'))

    def select_top_k(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select top-K candidates."""
        logits = self.forward(state, action_mask)
        probs = F.softmax(logits, dim=-1)

        allowed = int((action_mask > 0).sum(dim=-1).min().item())
        if allowed == 0:
            raise ValueError("At least one action must be allowed")
        top_probs, top_indices = torch.topk(probs, min(k, allowed), dim=-1)

        return top_indices, top_probs

    def compute_advantages(
        self,
        rewards: torch.Tensor,
        group_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute group-relative advantages.

        Args:
            rewards: (batch,) - rewards for each candidate
            group_ids: (batch,) - group ID for each candidate

        Returns:
            advantages: (batch,) - normalized advantages within groups
        """
        advantages = torch.zeros_like(rewards)

        unique_groups = torch.unique(group_ids)

        for gid in unique_groups:
            mask = (group_ids == gid)
            group_rewards = rewards[mask]

            # Normalize within group
            if len(group_rewards) > 1:
                mean = group_rewards.mean()
                std = group_rewards.std() + 1e-8
                group_advantages = (group_rewards - mean) / std
            else:
                group_advantages = torch.zeros_like(group_rewards)

            advantages[mask] = group_advantages

        return advantages

    def compute_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        action_masks: torch.Tensor,
        rewards: torch.Tensor,
        group_ids: torch.Tensor,
        old_log_probs: torch.Tensor,
        logit_bias: torch.Tensor | None = None,
        exploration_epsilon: float = 0.,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute GRPO loss.

        Args:
            states: (batch, state_dim)
            actions: (batch,) - selected actions
            action_masks: (batch, action_dim)
            rewards: (batch,) - rewards
            group_ids: (batch,) - group IDs for advantage computation
            old_log_probs: (batch,) - old log probs from behavior policy

        Returns:
            dict of losses
        """
        # Compute current log probs
        logits = self.forward(states, action_masks, logit_bias=logit_bias,
                              exploration_epsilon=exploration_epsilon)
        log_probs = F.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute group-relative advantages
        advantages = self.compute_advantages(rewards, group_ids)

        # Policy ratio
        ratio = torch.exp(action_log_probs - old_log_probs)

        # Clipped surrogate objective
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        with torch.no_grad():
            reference_logits = self._residual_logits(self.reference_net(states))
            if logit_bias is not None:
                reference_logits = reference_logits + logit_bias.detach()
            if self.policy_temperature != 1.:
                reference_logits = reference_logits/self.policy_temperature
            reference_logits = reference_logits.masked_fill(
                action_masks == 0, float("-inf")
            )
            reference_logits = self._exploration_logits(
                reference_logits, action_masks, exploration_epsilon)
            reference_probs = F.softmax(reference_logits, dim=-1)
        current_probs = F.softmax(logits, dim=-1)
        reference_kl = torch.sum(
            current_probs * (
                torch.log(current_probs.clamp_min(1e-8))
                - torch.log(reference_probs.clamp_min(1e-8))
            ),
            dim=-1,
        ).mean()

        # Total loss
        total_loss = policy_loss + self.kl_coef * reference_kl

        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "kl_div": reference_kl,
            "reference_kl": reference_kl,
            "mean_advantage": advantages.mean()
        }
