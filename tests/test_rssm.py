import torch

from wmsched_llm.world_model.rssm import RSSM


def make_model():
    return RSSM(state_dim=4, hidden_dim=8, latent_dim=3, action_dim=2, observation_dim=5)


def test_predictions_depend_on_recurrent_history():
    model = make_model()
    z = torch.zeros(1, 3)
    action = torch.zeros(1, 2)
    state = torch.ones(1, 4)
    first = model(torch.zeros(1, 8), z, action, state)
    second = model(first["h"], first["z"], action, state)
    assert not torch.allclose(first["predictions"]["latency"], second["predictions"]["latency"])


def test_all_prediction_heads_and_recurrence_receive_gradients():
    model = make_model()
    output = model(
        torch.zeros(2, 8), torch.zeros(2, 3), torch.randn(2, 2),
        torch.randn(2, 4), torch.randn(2, 5), generator=torch.Generator().manual_seed(2),
    )
    targets = {
        "queue_state": torch.zeros(2, 1), "resource_state": torch.zeros(2, 3),
        "quality": torch.ones(2, 1), "latency": torch.ones(2, 1),
        "constraint_violation": torch.zeros(2, 1),
    }
    model.compute_loss(output["predictions"], targets, output["kl_div"])["total_loss"].backward()
    assert model.gru.weight_hh.grad is not None
    for head in [model.queue_predictor, model.resource_predictor, model.quality_predictor,
                 model.latency_predictor, model.constraint_predictor]:
        assert next(head.parameters()).grad is not None


def test_seeded_rollout_is_reproducible():
    model = make_model()
    inputs = dict(
        h_init=torch.zeros(1, 8), z_init=torch.zeros(1, 3),
        actions=torch.zeros(1, 3, 2), states=torch.ones(1, 3, 4), num_steps=3,
    )
    a = model.rollout(**inputs, seed=9)
    b = model.rollout(**inputs, seed=9)
    assert torch.allclose(a["quality_prob"], b["quality_prob"])
