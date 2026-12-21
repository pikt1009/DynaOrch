"""RouteLLM-adapted baseline (ICLR 2025).

Adapted from: https://github.com/lm-sys/RouteLLM
Paper: "RouteLLM: Learning to Route LLMs with Preference Data"

Key adaptations for WMSched-LLM:
- Multi-model pool (not just 2 models)
- Hardware-aware cost modeling
- Privacy constraint support
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from .common import HashingTextEncoder, require_checkpoint


class RouteLLMClassifier(nn.Module):
    """Binary preference classifier adapted for multi-model ranking."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_models: int = 4
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_models = num_models

        # Embedding encoder for prompt
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # Per-model quality predictor
        self.quality_heads = nn.ModuleList([
            nn.Linear(hidden_dim // 2, 1) for _ in range(num_models)
        ])

    def forward(self, prompt_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prompt_embedding: (batch, input_dim)

        Returns:
            quality_scores: (batch, num_models)
        """
        features = self.encoder(prompt_embedding)

        scores = []
        for head in self.quality_heads:
            scores.append(head(features))

        return torch.cat(scores, dim=1)  # (batch, num_models)


class RouteLLMRouter:
    """RouteLLM routing baseline adapted for multi-model pool."""

    def __init__(
        self,
        model_pool: List[str],
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        checkpoint_path: Optional[Path] = None,
        device: str = "cpu",
        evaluation_mode: bool = False,
        embedder=None,
    ):
        """
        Args:
            model_pool: List of model identifiers
            embedding_model: Sentence transformer model
            checkpoint_path: Path to trained classifier checkpoint
            device: Device for inference
        """
        self.model_pool = model_pool
        self.embedding_model_name = embedding_model
        self.device = device

        # Load embedding model
        self.embedder = embedder or HashingTextEncoder(384 if "MiniLM" in embedding_model else 768)

        # Initialize classifier
        self.classifier = RouteLLMClassifier(
            input_dim=384 if "MiniLM" in embedding_model else 768,
            num_models=len(model_pool)
        ).to(device)

        # Load checkpoint if provided
        if evaluation_mode:
            require_checkpoint(checkpoint_path, "RouteLLM-adapted")
        if checkpoint_path and checkpoint_path.exists():
            self.classifier.load_state_dict(torch.load(checkpoint_path, map_location=device))
            self.classifier.eval()
            print(f"[RouteLLM] Loaded checkpoint from {checkpoint_path}")

    def embed_prompt(self, prompt: str) -> torch.Tensor:
        """Encode prompt to embedding."""
        embedding = self.embedder.encode(prompt, convert_to_tensor=True)
        return embedding.unsqueeze(0).to(self.device)

    def route(
        self,
        prompt: str,
        candidate_models: Optional[List[str]] = None,
        hardware_profiles: Optional[Dict[str, Dict]] = None,
        privacy_constraint: Optional[str] = None
    ) -> str:
        """
        Route request to best model.

        Args:
            prompt: Input prompt
            candidate_models: Subset of model_pool to consider
            hardware_profiles: {model_key: {latency, memory, ...}}
            privacy_constraint: Privacy level constraint

        Returns:
            selected_model: Model identifier
        """
        candidates = candidate_models if candidate_models else self.model_pool

        # Filter by privacy if needed
        if privacy_constraint:
            candidates = self._filter_by_privacy(
                candidates, privacy_constraint, hardware_profiles
            )

        if not candidates:
            raise ValueError("No candidate models after privacy filtering")

        # Get quality predictions
        with torch.no_grad():
            prompt_emb = self.embed_prompt(prompt)
            quality_scores = self.classifier(prompt_emb).squeeze(0)  # (num_models,)

        # Map to candidate indices
        candidate_indices = [self.model_pool.index(m) for m in candidates]
        candidate_scores = quality_scores[candidate_indices]

        # RouteLLM strategy: pick highest predicted quality
        # (Can be extended with cost-quality tradeoff)
        best_idx = torch.argmax(candidate_scores).item()
        selected_model = candidates[best_idx]

        return selected_model

    def _filter_by_privacy(
        self,
        candidates: List[str],
        privacy_level: str,
        hardware_profiles: Optional[Dict[str, Dict]],
    ) -> List[str]:
        """Filter models by privacy constraint."""
        if hardware_profiles is None:
            raise ValueError("Privacy filtering requires candidate location metadata")
        allowed_locations = {
            "cloud": {"cloud", "edge", "private"},
            "edge": {"edge", "private"},
            "private": {"private"},
        }.get(privacy_level)
        if allowed_locations is None:
            raise ValueError(f"Unknown privacy constraint: {privacy_level}")
        return [
            model for model in candidates
            if str(hardware_profiles.get(model, {}).get("location", "")) in allowed_locations
        ]

    def train_step(
        self,
        prompt_batch: List[str],
        preference_labels: torch.Tensor,
        optimizer: torch.optim.Optimizer
    ) -> float:
        """
        Single training step with preference pairs.

        Args:
            prompt_batch: List of prompts
            preference_labels: (batch, num_models) binary labels (1=good, 0=bad)
            optimizer: Optimizer

        Returns:
            loss_value: Scalar loss
        """
        self.classifier.train()

        # Encode prompts
        embeddings = []
        for prompt in prompt_batch:
            emb = self.embed_prompt(prompt)
            embeddings.append(emb)
        embeddings = torch.cat(embeddings, dim=0)  # (batch, input_dim)

        # Forward
        quality_scores = self.classifier(embeddings)  # (batch, num_models)

        # BCE loss
        loss_fn = nn.BCEWithLogitsLoss()
        loss = loss_fn(quality_scores, preference_labels.float())

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.classifier.eval()

        return loss.item()


def main():
    """Test RouteLLM router."""
    print("[Test] RouteLLM Router")

    model_pool = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-4B",
        "Qwen/Qwen2.5-8B"
    ]

    router = RouteLLMRouter(
        model_pool=model_pool,
        device="cpu"
    )

    test_prompt = "Solve: 2x + 5 = 13"

    selected = router.route(
        prompt=test_prompt,
        candidate_models=model_pool[:3]
    )

    print(f"  Prompt: {test_prompt}")
    print(f"  Selected: {selected}")

    # Test training step
    optimizer = torch.optim.Adam(router.classifier.parameters(), lr=1e-4)

    batch = [test_prompt, "What is the capital of France?"]
    labels = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]])  # (2, 4)

    loss = router.train_step(batch, labels, optimizer)
    print(f"  Training loss: {loss:.4f}")

    print("\n[Test] RouteLLM router OK!")


if __name__ == "__main__":
    main()
