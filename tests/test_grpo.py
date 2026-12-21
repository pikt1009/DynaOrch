import torch

from wmsched_llm.routing.grpo import GRPORouter


def test_forbidden_actions_are_never_selected():
    router = GRPORouter(state_dim=4, action_dim=3, hidden_dim=8)
    indices, _ = router.select_top_k(torch.ones(1, 4), torch.tensor([[1, 0, 1]]), k=2)
    assert 1 not in indices.tolist()[0]


def test_singleton_and_multi_group_advantages_are_finite():
    router = GRPORouter(state_dim=4, action_dim=3, hidden_dim=8)
    values = router.compute_advantages(torch.tensor([1.0, 2.0, 4.0]), torch.tensor([0, 1, 1]))
    assert torch.isfinite(values).all()
    assert values[0] == 0


def test_loss_uses_distribution_level_reference_kl():
    router = GRPORouter(state_dim=4, action_dim=3, hidden_dim=8)
    states = torch.randn(4, 4)
    masks = torch.ones(4, 3)
    actions = torch.tensor([0, 1, 2, 0])
    with torch.no_grad():
        old = torch.log_softmax(router(states, masks), -1).gather(1, actions[:, None]).squeeze(1)
        router.policy_net[-1].bias.add_(0.5 * torch.tensor([1.0, -1.0, 0.5]))
    losses = router.compute_loss(states, actions, masks, torch.arange(4.0), torch.tensor([0, 0, 1, 1]), old)
    assert losses["reference_kl"] > 0
