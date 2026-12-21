import copy

import pytest
import torch

from wmsched_llm.multinode.full_dispatch import dispatch_actor


def test_exact_group_advantages_keep_return_gap_magnitude_and_policy_weighted_zero_mean():
    from wmsched_llm.multinode.dispatch_exact_grpo import relative_advantages
    rewards = torch.tensor([0., .0001, 0., 1.])
    groups = torch.tensor([0, 0, 1, 1])
    weights = torch.tensor([.75, .25, .75, .25])
    advantage = relative_advantages(rewards, groups, weights)
    assert torch.allclose(advantage[:2], advantage[2:] * .0001, atol=1e-7)
    for group in (0, 1):
        mask = groups == group
        assert abs(float((advantage[mask] * weights[mask]).sum())) < 1e-6


def test_exact_objective_gradient_matches_enumerated_expected_return():
    from wmsched_llm.multinode.dispatch_exact_grpo import exact_loss, relative_advantages
    actor = dispatch_actor(dict(state_names=["x"], actions=[0, 1, 2]),
        dict(seed=7, hidden_dim=8), "cpu")
    states = torch.ones(3, 13)
    masks = torch.tensor([[1., 1., 0.]]).expand(3, -1)
    states, masks = states[:2], masks[:2]
    logits = actor(states, masks)
    weights = logits.softmax(-1)[0, :2].detach()
    rewards = torch.tensor([0., 1.])
    batch = dict(states=states, action_masks=masks, actions=torch.tensor([0, 1]),
        logit_bias=torch.zeros_like(masks), old_log_probs=weights.log(),
        group_ids=torch.tensor([0, 0]), rewards=rewards, behavior_weights=weights)
    loss = exact_loss(actor, batch)["total_loss"]
    grad = torch.autograd.grad(loss, actor.policy_net[-1].bias)[0]
    expectation = -(actor(states, masks).softmax(-1)[0, :2] * rewards).sum()
    direct = torch.autograd.grad(expectation, actor.policy_net[-1].bias)[0]
    scale = relative_advantages(rewards, batch["group_ids"], weights)[1] / .5
    assert torch.allclose(grad, direct * scale, atol=1e-6)
    assert grad[1] < 0 and grad[0] > 0 and grad[2] == 0


def test_exact_collector_covers_all_legal_actions_once_and_stores_actual_behavior_weights():
    from tests.test_full_dispatch import case
    from wmsched_llm.multinode.dispatch_exact_grpo import collect_exact_groups
    data, norm, predictor, scorer, cfg, binary, refs, constraint = case()
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    batch, audit = collect_exact_groups(data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.},
        norm, actor, binary, [(0, 0)], refs, constraint, candidate=0)
    legal = batch["action_masks"][0].nonzero().flatten().tolist()
    assert sorted(batch["actions"].tolist()) == legal
    assert abs(float(batch["behavior_weights"].sum()) - 1.) < 1e-6
    expected = actor(batch["states"], batch["action_masks"], logit_bias=batch["logit_bias"]).log_softmax(-1)
    assert torch.allclose(expected.gather(1, batch["actions"][:, None]).flatten(), batch["old_log_probs"])
    assert audit["shared_prefix_verified"] and audit["unique_actions"] == len(legal)


def test_acceptance_rejects_joint_regression_even_when_reward_and_quality_increase():
    from wmsched_llm.multinode.dispatch_exact_grpo import acceptable
    before = dict(joint=10, reward=5., quality={"gsm8k": 12, "mbpp": 5})
    assert not acceptable(dict(before, joint=9, reward=6.), before)
    assert not acceptable(dict(before, joint=11, reward=6., quality={"gsm8k": 11, "mbpp": 9}), before)
    assert acceptable(dict(before, joint=11, reward=6.), before)
    assert not acceptable(dict(before), before)


def test_exact_groups_reject_malformed_probability_weights_and_nonfinite_rewards():
    from wmsched_llm.multinode.dispatch_exact_grpo import relative_advantages
    for rewards, weights in [(torch.tensor([0., float("nan")]), torch.tensor([.5, .5])),
            (torch.tensor([0., 1.]), torch.tensor([.3, .3])),
            (torch.tensor([0., 1.]), torch.tensor([-.1, 1.1]))]:
        with pytest.raises(ValueError):
            relative_advantages(rewards, torch.tensor([0, 0]), weights)


@pytest.mark.parametrize("method", ["exact", "legacy"])
def test_finetune_is_fit_only_keeps_warmstart_control_and_reproduces_frozen_trace(tmp_path, method):
    from tests.test_full_dispatch import case
    from wmsched_llm.multinode.dispatch_exact_grpo import finetune
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    config = dict(seed=7, hidden_dim=8, grpo_epochs=2, groups_per_epoch=2,
        group_size=4, update_epochs=2, grpo_learning_rate=.001, epsilon=.2, candidate=0)
    actor = dispatch_actor(data, config, "cpu")
    report = finetune(data, dict(normalizer=norm, predictor=predictor), scorer,
        {"gsm8k": None, "mbpp": None}, binary, actor, config, tmp_path / method, "cpu", method=method)
    assert report["frozen_match"] and report["optimizer_steps"] == 4
    assert not report["check_scored"] and not report["external_scored"] and not report["reserved_scored"]
    assert report["final"]["joint"] >= report["start"]["joint"]
    assert all(report["final"]["quality"][t] >= n for t, n in report["start"]["quality"].items())
    assert (tmp_path / method / "warmstart.pt").is_file()
    assert (tmp_path / method / "selected_fit.parquet").is_file()


def test_invalid_fit_event_is_rejected_explicitly():
    from tests.test_full_dispatch import case
    from wmsched_llm.multinode.dispatch_exact_grpo import collect_exact_groups
    data, norm, predictor, scorer, cfg, binary, refs, constraint = case()
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    with pytest.raises(ValueError, match="FIT event"):
        collect_exact_groups(data, predictor, scorer, {}, norm, actor, binary,
            [(999, 0)], refs, constraint)


def test_exact_loss_rejects_duplicated_actions_instead_of_silently_overweighting_them():
    from wmsched_llm.multinode.dispatch_exact_grpo import exact_loss
    actor = dispatch_actor(dict(state_names=["x"], actions=[0, 1]),
        dict(seed=7, hidden_dim=8), "cpu")
    batch = dict(states=torch.ones(2, 9), action_masks=torch.ones(2, 2),
        logit_bias=torch.zeros(2, 2), actions=torch.tensor([0, 0]),
        old_log_probs=torch.tensor([.5, .5]).log(), behavior_weights=torch.tensor([.5, .5]),
        group_ids=torch.tensor([0, 0]), rewards=torch.tensor([0., 1.]))
    with pytest.raises(ValueError, match="exact legal"):
        exact_loss(actor, batch)


def test_rejected_updates_restore_real_adam_moments_and_policy(tmp_path, monkeypatch):
    from tests.test_full_dispatch import case
    from wmsched_llm.multinode.dispatch_exact_grpo import finetune
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    config = dict(seed=7, hidden_dim=8, grpo_epochs=2, groups_per_epoch=1,
        group_size=4, update_epochs=1, grpo_learning_rate=.001, epsilon=.2, candidate=0)
    actor = dispatch_actor(data, config, "cpu")
    # Bias 5 exceeds the bounded residual difference 4, so each greedy service
    # trace remains identical: all genuine gradient proposals must be rejected.
    actor.anchor_strength = {"gsm8k": 5., "mbpp": 5.}
    before = copy.deepcopy(actor.policy_net.state_dict())
    instances = []
    original = torch.optim.Adam
    class ObservedAdam(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.restores = 0
            instances.append(self)
        def load_state_dict(self, state_dict):
            self.restores += 1
            return super().load_state_dict(state_dict)
    monkeypatch.setattr(torch.optim, "Adam", ObservedAdam)
    report = finetune(data, dict(normalizer=norm, predictor=predictor), scorer,
        {"gsm8k": None, "mbpp": None}, binary, actor, config, tmp_path / "rejected", "cpu")
    assert report["accepted_updates"] == 0
    assert len(instances) == 1 and instances[0].restores == 2
    assert instances[0].state_dict()["state"] == {}
    assert all(torch.equal(value, actor.policy_net.state_dict()[key]) for key, value in before.items())
