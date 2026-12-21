"""RSSM (Recurrent State-Space Model) world model implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from torch.distributions import Normal

try:
    from tensordict.nn import TensorDictModule
    TORCHRL_AVAILABLE = True
except ImportError:
    TensorDictModule = None
    TORCHRL_AVAILABLE = False


class RSSM(nn.Module):
    """Recurrent State-Space Model for world modeling."""

    def __init__(
        self,
        state_dim: int = 256,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        action_dim: int = 32,
        observation_dim: int = 128,
        beta: float = 1.0
    ):
        super().__init__()

        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.observation_dim = observation_dim
        self.beta = beta

        # Deterministic state transition: h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}, s_{t-1}])
        self.gru = nn.GRUCell(
            input_size=latent_dim + action_dim + state_dim,
            hidden_size=hidden_dim
        )

        # Prior: p(z_t | h_t)
        self.prior_net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim * 2)  # mean and log_std
        )

        # Posterior: q(z_t | h_t, o_t)
        self.posterior_net = nn.Sequential(
            nn.Linear(hidden_dim + observation_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim * 2)  # mean and log_std
        )

        # Prediction heads
        self.queue_predictor = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # Continuous queue state
        )

        self.resource_predictor = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3)  # GPU util, memory, temperature
        )

        self.quality_predictor = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # Binary quality probability
        )

        self.latency_predictor = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # Continuous latency
        )

        self.constraint_predictor = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # Binary constraint violation probability
        )

    def compute_prior(self, h: torch.Tensor) -> Tuple[Normal, torch.Tensor, torch.Tensor]:
        """Compute prior p(z_t | h_t)."""
        params = self.prior_net(h)
        mean, log_std = torch.chunk(params, 2, dim=-1)
        std = F.softplus(log_std) + 1e-5
        dist = Normal(mean, std)
        return dist, mean, std

    def compute_posterior(self, h: torch.Tensor, o: torch.Tensor) -> Tuple[Normal, torch.Tensor, torch.Tensor]:
        """Compute posterior q(z_t | h_t, o_t)."""
        params = self.posterior_net(torch.cat([h, o], dim=-1))
        mean, log_std = torch.chunk(params, 2, dim=-1)
        std = F.softplus(log_std) + 1e-5
        dist = Normal(mean, std)
        return dist, mean, std

    def transition(
        self,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a: torch.Tensor,
        s: torch.Tensor
    ) -> torch.Tensor:
        """Deterministic transition: h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}, s_{t-1}])."""
        gru_input = torch.cat([z_prev, a, s], dim=-1)
        h = self.gru(gru_input, h_prev)
        return h

    def predict(self, h: torch.Tensor, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run all prediction heads."""
        features = torch.cat([h, z], dim=-1)

        return {
            "queue_state": self.queue_predictor(features),
            "resource_state": self.resource_predictor(features),
            "quality_prob": torch.sigmoid(self.quality_predictor(features)),
            "latency": F.softplus(self.latency_predictor(features)),
            "constraint_violation_prob": torch.sigmoid(self.constraint_predictor(features))
        }

    def forward(
        self,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a: torch.Tensor,
        s: torch.Tensor,
        o: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict:
        """
        One step forward.

        Args:
            h_prev: Previous deterministic state (batch, hidden_dim)
            z_prev: Previous stochastic latent (batch, latent_dim)
            a: Action (batch, action_dim)
            s: Current state observation (batch, state_dim)
            o: Next observation (batch, observation_dim) - only for training

        Returns:
            dict with h, z, prior, posterior (if o provided), predictions, kl_div
        """
        # Transition
        h = self.transition(h_prev, z_prev, a, s)

        # Prior
        prior_dist, prior_mean, prior_std = self.compute_prior(h)

        # Sample from posterior if observation provided (training), else use prior (planning)
        if o is not None:
            posterior_dist, posterior_mean, posterior_std = self.compute_posterior(h, o)
            noise = torch.empty_like(posterior_mean).normal_(generator=generator)
            z = posterior_mean + posterior_std * noise
            kl_div = torch.distributions.kl_divergence(posterior_dist, prior_dist).sum(dim=-1)
        else:
            noise = torch.empty_like(prior_mean).normal_(generator=generator)
            z = prior_mean + prior_std * noise
            posterior_dist = None
            kl_div = torch.zeros(h.shape[0], device=h.device)

        # Predictions
        predictions = self.predict(h, z)

        return {
            "h": h,
            "z": z,
            "prior_dist": prior_dist,
            "posterior_dist": posterior_dist,
            "predictions": predictions,
            "kl_div": kl_div
        }

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        kl_div: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute RSSM loss.

        Args:
            predictions: Output from predict()
            targets: Ground truth values
            kl_div: KL divergence from forward()

        Returns:
            dict of losses
        """
        # Reconstruction losses
        queue_loss = F.mse_loss(predictions["queue_state"], targets["queue_state"])
        resource_loss = F.mse_loss(predictions["resource_state"], targets["resource_state"])
        latency_loss = F.mse_loss(predictions["latency"], targets["latency"])

        # BCE for binary predictions
        quality_loss = F.binary_cross_entropy(
            predictions["quality_prob"],
            targets["quality"],
            reduction="mean"
        )
        constraint_loss = F.binary_cross_entropy(
            predictions["constraint_violation_prob"],
            targets["constraint_violation"],
            reduction="mean"
        )

        # Total reconstruction loss
        recon_loss = (
            queue_loss +
            resource_loss +
            latency_loss +
            quality_loss +
            constraint_loss
        )

        # KL loss with beta weighting
        kl_loss = self.beta * kl_div.mean()

        # Total loss
        total_loss = recon_loss + kl_loss

        return {
            "total_loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "queue_loss": queue_loss,
            "resource_loss": resource_loss,
            "latency_loss": latency_loss,
            "quality_loss": quality_loss,
            "constraint_loss": constraint_loss
        }

    def rollout(
        self,
        h_init: torch.Tensor,
        z_init: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        num_steps: int,
        seed: Optional[int] = None,
    ) -> Dict:
        """
        H-step rollout for planning.

        Args:
            h_init: Initial deterministic state (batch, hidden_dim)
            z_init: Initial stochastic latent (batch, latent_dim)
            actions: Planned actions (batch, num_steps, action_dim)
            states: State observations (batch, num_steps, state_dim)
            num_steps: Number of steps to roll out

        Returns:
            dict with predicted trajectories
        """
        batch_size = h_init.shape[0]

        h, z = h_init, z_init

        all_predictions = {
            "queue_state": [],
            "resource_state": [],
            "quality_prob": [],
            "latency": [],
            "constraint_violation_prob": []
        }

        generator = None
        if seed is not None:
            generator = torch.Generator(device=h_init.device).manual_seed(seed)
        for t in range(num_steps):
            # Forward step (no observation, use prior)
            out = self.forward(h, z, actions[:, t], states[:, t], o=None, generator=generator)

            h = out["h"]
            z = out["z"]

            # Collect predictions
            for key, val in out["predictions"].items():
                all_predictions[key].append(val)

        # Stack predictions
        for key in all_predictions:
            all_predictions[key] = torch.stack(all_predictions[key], dim=1)  # (batch, num_steps, ...)

        return all_predictions
