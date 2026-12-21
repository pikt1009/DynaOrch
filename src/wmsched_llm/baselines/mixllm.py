"""MixLLM-Routing baseline (NAACL 2025).

Dynamic mixture of experts routing with learned gating.
Paper: "MixLLM: Dynamic Routing for Heterogeneous LLM Inference"

Key concepts:
- Soft gating function (vs hard assignment)
- Context-aware routing weights
- Optional ensemble via weighted outputs
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from .common import HashingTextEncoder, require_checkpoint


class MixLLMGatingNetwork(nn.Module):
    """Gating network for soft routing."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_experts: int = 4,
        temperature: float = 1.0
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.temperature = temperature

        # Context encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU()
        )

        # Gating head
        self.gate = nn.Linear(hidden_dim // 2, num_experts)

    def forward(
        self,
        context_embedding: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute soft routing weights.

        Args:
            context_embedding: (batch, input_dim)
            action_mask: (batch, num_experts) - 1 for allowed, 0 for forbidden

        Returns:
            weights: (batch, num_experts) - normalized routing weights
            logits: (batch, num_experts) - raw logits before softmax
        """
        features = self.encoder(context_embedding)
        logits = self.gate(features) / self.temperature

        # Apply action mask
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, -1e9)

        # Softmax
        weights = F.softmax(logits, dim=1)

        return weights, logits


class MixLLMRouter:
    """MixLLM router with soft gating."""

    def __init__(
        self,
        model_pool: List[str],
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        checkpoint_path: Optional[Path] = None,
        temperature: float = 1.0,
        top_k: int = 1,
        device: str = "cpu",
        evaluation_mode: bool = False,
        embedder=None,
    ):
        """
        Args:
            model_pool: List of model identifiers
            embedding_model: Sentence transformer model
            checkpoint_path: Path to trained gating network
            temperature: Softmax temperature (higher = more uniform)
            top_k: Number of experts to route to (1=hard, >1=soft ensemble)
            device: Device for inference
        """
        self.model_pool = model_pool
        self.embedding_model_name = embedding_model
        self.top_k = top_k
        self.device = device

        # Load embedding model
        self.embedder = embedder or HashingTextEncoder(384 if "MiniLM" in embedding_model else 768)

        # Initialize gating network
        self.gating_network = MixLLMGatingNetwork(
            input_dim=384 if "MiniLM" in embedding_model else 768,
            num_experts=len(model_pool),
            temperature=temperature
        ).to(device)

        # Load checkpoint
        if evaluation_mode:
            require_checkpoint(checkpoint_path, "MixLLM-adapted")
        if checkpoint_path and checkpoint_path.exists():
            self.gating_network.load_state_dict(
                torch.load(checkpoint_path, map_location=device)
            )
            self.gating_network.eval()
            print(f"[MixLLM] Loaded checkpoint from {checkpoint_path}")

    def embed_prompt(self, prompt: str) -> torch.Tensor:
        """Encode prompt to embedding."""
        embedding = self.embedder.encode(prompt, convert_to_tensor=True)
        return embedding.unsqueeze(0).to(self.device)

    def route(
        self,
        prompt: str,
        candidate_models: Optional[List[str]] = None,
        return_weights: bool = False
    ) -> str:
        """
        Route request to top-1 expert.

        Args:
            prompt: Input prompt
            candidate_models: Subset of model_pool
            return_weights: Also return routing weights

        Returns:
            selected_model: Model identifier (or (model, weights) if return_weights)
        """
        candidates = candidate_models if candidate_models else self.model_pool

        # Build action mask
        action_mask = torch.zeros(1, len(self.model_pool), device=self.device)
        for model in candidates:
            idx = self.model_pool.index(model)
            action_mask[0, idx] = 1

        # Compute routing weights
        with torch.no_grad():
            context_emb = self.embed_prompt(prompt)
            weights, logits = self.gating_network(context_emb, action_mask)

        weights = weights.squeeze(0).cpu().numpy()

        # Select top-1
        candidate_indices = [self.model_pool.index(m) for m in candidates]
        candidate_weights = weights[candidate_indices]
        best_idx = np.argmax(candidate_weights)
        selected_model = candidates[best_idx]

        if return_weights:
            return selected_model, weights
        return selected_model

    def route_top_k(
        self,
        prompt: str,
        candidate_models: Optional[List[str]] = None
    ) -> List[Tuple[str, float]]:
        """
        Route to top-k experts with weights.

        Args:
            prompt: Input prompt
            candidate_models: Subset of model_pool

        Returns:
            top_k_experts: [(model, weight), ...] sorted by weight descending
        """
        candidates = candidate_models if candidate_models else self.model_pool

        selected_model, weights = self.route(
            prompt, candidate_models, return_weights=True
        )

        # Get top-k from candidates
        candidate_pairs = []
        for model in candidates:
            idx = self.model_pool.index(model)
            candidate_pairs.append((model, weights[idx]))

        # Sort by weight
        candidate_pairs.sort(key=lambda x: x[1], reverse=True)

        return candidate_pairs[:self.top_k]

    def train_step(
        self,
        prompt_batch: List[str],
        target_distributions: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        action_masks: Optional[torch.Tensor] = None
    ) -> float:
        """
        Single training step with distillation or supervised labels.

        Args:
            prompt_batch: List of prompts
            target_distributions: (batch, num_experts) - target routing weights
            optimizer: Optimizer
            action_masks: (batch, num_experts) - optional action constraints

        Returns:
            loss_value: Scalar loss
        """
        self.gating_network.train()

        # Encode prompts
        embeddings = []
        for prompt in prompt_batch:
            emb = self.embed_prompt(prompt)
            embeddings.append(emb)
        embeddings = torch.cat(embeddings, dim=0)

        # Forward
        pred_weights, pred_logits = self.gating_network(embeddings, action_masks)

        # KL divergence loss
        # KL(target || pred) = sum(target * log(target / pred))
        loss = F.kl_div(
            F.log_softmax(pred_logits, dim=1),
            target_distributions,
            reduction='batchmean'
        )

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return loss.item()


def main():
    """Test MixLLM router."""
    print("[Test] MixLLM Router")

    model_pool = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B",
        "Qwen/Qwen2.5-8B"
    ]

    router = MixLLMRouter(
        model_pool=model_pool,
        top_k=2,
        temperature=1.0,
        device="cpu"
    )

    test_prompt = "Solve the differential equation: dy/dx = 2x"

    # Top-1 routing
    selected = router.route(test_prompt, candidate_models=model_pool[:3])
    print(f"  Prompt: {test_prompt}")
    print(f"  Selected (top-1): {selected}")

    # Top-k routing
    top_k = router.route_top_k(test_prompt, candidate_models=model_pool[:3])
    print(f"\n  Top-k routing (k={router.top_k}):")
    for model, weight in top_k:
        print(f"    {model}: {weight:.3f}")

    # Test training
    optimizer = torch.optim.Adam(router.gating_network.parameters(), lr=1e-4)

    batch = [test_prompt, "What is the capital of France?"]
    # Target: prefer model 2 for prompt 0, model 1 for prompt 1
    targets = torch.tensor([
        [0.1, 0.2, 0.6, 0.1],  # Prefer Qwen2.5-4B
        [0.1, 0.7, 0.15, 0.05]  # Prefer Qwen2.5-1.5B
    ])

    loss = router.train_step(batch, targets, optimizer)
    print(f"\n  Training loss: {loss:.4f}")

    print("\n[Test] MixLLM router OK!")


if __name__ == "__main__":
    main()
