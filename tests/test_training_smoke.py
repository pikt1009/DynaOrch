import torch

from wmsched_llm.world_model.features import RunningNormalizer
from wmsched_llm.world_model.rssm import RSSM
from wmsched_llm.world_model.trainer import train_rssm


def test_two_step_training_saves_reloadable_checkpoint(tmp_path):
    model = RSSM(state_dim=4, hidden_dim=8, latent_dim=3, action_dim=2, observation_dim=5)
    batch = {
        "state": torch.randn(4, 4), "action": torch.randn(4, 2),
        "observation": torch.randn(4, 5), "queue_state": torch.randn(4, 1),
        "resource_state": torch.randn(4, 3), "quality": torch.rand(4, 1),
        "latency": torch.rand(4, 1), "constraint_violation": torch.rand(4, 1),
    }
    path = tmp_path / "rssm.pt"
    train_rssm(model, batch, steps=2, checkpoint_path=path, normalizer=RunningNormalizer(4))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["schema_version"] == "1.0"
    assert "normalizer" in saved and "model" in saved
