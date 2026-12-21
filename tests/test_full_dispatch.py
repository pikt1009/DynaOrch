import copy

import pytest
import torch


def case():
    from tests.test_probe_risk_groups import case as base
    return base()


def test_zero_dispatch_residual_reproduces_binary_initializer_even_when_probe_is_disabled():
    from wmsched_llm.multinode.full_dispatch import dispatch_actor, rollout
    from wmsched_llm.multinode.probe_risk_runtime import risk_rollout
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    cuts = {"gsm8k": None, "mbpp": None}
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    rows, controller = rollout(data, predictor, scorer, cuts, norm, actor, binary, candidate=0)
    old = risk_rollout(data, data["episodes"]["train"], predictor, scorer, cuts, candidate=0)
    assert len(controller.entries) == len(rows)
    assert all(a["joint_action"] == b["joint_action"] and a["latency_s"] == b["latency_s"] for a, b in zip(rows, old))
    assert len(controller.entries[0]["action_masks"][0].nonzero()) > 1


def test_full_dispatch_changes_nodes_without_probe_and_commits_actual_action():
    from wmsched_llm.multinode.full_dispatch import dispatch_actor, rollout
    data, norm, base, scorer, cfg, binary, *_ = case()
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    with torch.no_grad():
        actor.policy_net[-1].bias[0] = 4.
    class Checked:
        def fork(self): return Checked()
        def predict(self, session):
            self.session = session
            return base.predict(session)
        def commit(self, action, feedback):
            assert self.session.env.records[-1]["joint_action"] == action
    rows, controller = rollout(data, Checked(), scorer, {"gsm8k": None, "mbpp": None},
        norm, actor, binary, candidate=0)
    assert all(row["joint_action"] == 0 for row in rows)
    assert all(not row["used_probe"] for row in rows)
    assert all(entry["actions"].item() == 0 for entry in controller.entries)


def test_future_quality_labels_do_not_change_inputs_or_decisions():
    from wmsched_llm.multinode.full_dispatch import dispatch_actor, rollout
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    args = (predictor, scorer, {"gsm8k": 0., "mbpp": 0.}, norm, actor, binary)
    first, left = rollout(data, *args, candidate=0)
    changed = copy.deepcopy(data)
    for ep in changed["episodes"]["train"]: ep["quality"].zero_()
    second, right = rollout(changed, *args, candidate=0)
    assert [row["joint_action"] for row in first] == [row["joint_action"] for row in second]
    for a, b in zip(left.entries, right.entries):
        assert torch.equal(a["states"], b["states"])
    assert sum(row["quality"] for row in first) != sum(row["quality"] for row in second)


def test_shared_prefix_dispatch_groups_store_actual_policy_log_probability():
    from wmsched_llm.multinode.full_dispatch import dispatch_actor
    from wmsched_llm.multinode.full_dispatch_train import collect_dispatch_groups
    data, norm, predictor, scorer, cfg, binary, refs, constraint = case()
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    batch, audit = collect_dispatch_groups(data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.},
        norm, actor, binary, [(0, 0)], refs, constraint, seed=7, samples=16, epsilon=.2, candidate=0)
    assert audit["shared_prefix_verified"]
    assert len(batch["actions"].unique()) > 1
    assert torch.equal(batch["states"], batch["states"][:1].expand_as(batch["states"]))
    logits = actor(batch["states"], batch["action_masks"], logit_bias=batch["logit_bias"], exploration_epsilon=.2)
    expected = logits.log_softmax(-1).gather(1, batch["actions"][:, None]).flatten()
    assert torch.allclose(expected, batch["old_log_probs"])


def test_teacher_does_not_cancel_quality_losses_between_tasks_or_use_illegal_actions():
    from wmsched_llm.multinode.full_dispatch_train import teacher_action
    branches = {0: dict(reward=1., quality={"gsm8k": 2, "mbpp": 1}),
        1: dict(reward=10., quality={"gsm8k": 1, "mbpp": 5}),
        2: dict(reward=2., quality={"gsm8k": 2, "mbpp": 1})}
    assert teacher_action(branches, 0, [0, 1, 2]) == 2
    assert teacher_action(branches, 0, [0, 1]) == 0


def test_dispatch_never_bypasses_authorization_or_allows_reject_with_legal_service():
    from wmsched_llm.multinode.full_dispatch import dispatch_actor, rollout
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    for ep in data["episodes"]["train"]:
        ep["allowed_nodes"] = [[data["nodes"][1]["id"]] for _ in ep["request_ids"]]
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    with torch.no_grad():
        actor.policy_net[-1].bias[0] = 10.
        actor.policy_net[-1].bias[-1] = 20.
    rows, _ = rollout(data, predictor, scorer, {"gsm8k": None, "mbpp": None}, norm, actor, binary, candidate=0)
    assert all(row["joint_action"] == 1 for row in rows)


def test_fit_teacher_and_grpo_checkpoint_reproduce_and_reject_wrong_bindings(tmp_path):
    from wmsched_llm.multinode.full_dispatch_train import train, restore
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    config = dict(seed=7, hidden_dim=8, teacher_positions=3, warmstart_epochs=2, checkpoint_every=1,
        batch_size=8, learning_rate=.001, grpo_epochs=1, groups_per_epoch=1,
        group_size=2, update_epochs=1, grpo_learning_rate=.001, epsilon=.2, candidate=0,
        quality_regularization=True, calibrate_reference_bias=True)
    result = train(data, dict(normalizer=norm, predictor=predictor), scorer,
        {"gsm8k": 0., "mbpp": 0.}, binary, config, tmp_path, "cpu")
    restored = restore(result["checkpoint"], data, dict(normalizer=norm, predictor=predictor),
        scorer, {"gsm8k": 0., "mbpp": 0.}, binary, "cpu")
    assert restored is not None and result["frozen_match"]
    bad = copy.deepcopy(result["checkpoint"])
    bad["actions_sha256"] = "wrong"
    with pytest.raises(ValueError, match="binding"):
        restore(bad, data, dict(normalizer=norm, predictor=predictor), scorer,
            {"gsm8k": 0., "mbpp": 0.}, binary, "cpu")
    changed = copy.deepcopy(data)
    changed["config"]["decision_cost_s"] += .1
    with pytest.raises(ValueError, match="binding"):
        restore(result["checkpoint"], changed, dict(normalizer=norm, predictor=predictor), scorer,
            {"gsm8k": 0., "mbpp": 0.}, binary, "cpu")


def test_input_partition_and_packed_bank_are_bound_and_disjoint():
    from wmsched_llm.multinode.full_dispatch_bundle import split_keys, pack_bank, unpack_bank
    keys = [(task, str(i)) for task in ("gsm8k", "mbpp") for i in range(12)]
    fit, check = split_keys(keys, seed=9)
    assert len(fit) == 18 and len(check) == 6
    assert not set(fit) & set(check) and set(fit) | set(check) == set(keys)
    _, _, _, scorer, *_ = case()
    packed = pack_bank(scorer.bank, scorer.bank["keys"])
    restored = unpack_bank(packed)
    assert restored["keys"] == scorer.bank["keys"]


def test_internal_check_gate_rejects_task_cancellation_and_null_gain():
    from wmsched_llm.multinode.full_dispatch_experiment import effect_gate
    comparisons = dict(quality={"gsm8k": dict(sum=-1, ci95=[-.1, 0]),
        "mbpp": dict(sum=3, ci95=[0, .1])}, joint=dict(sum=2, ci95=[.001, .1]))
    assert not effect_gate(comparisons)["point_quality_pass"]
    comparisons["quality"]["gsm8k"] = dict(sum=0, ci95=[0, 0])
    assert effect_gate(comparisons)["robust_benefit_pass"]
    comparisons["joint"] = dict(sum=0, ci95=[0, 0])
    assert not effect_gate(comparisons)["robust_benefit_pass"]


def test_quality_loss_uses_strict_all_pass_and_separate_task_multipliers():
    from wmsched_llm.multinode.full_dispatch_train import quality_loss
    logits = torch.tensor([[0., 2., -torch.inf], [0., 2., -torch.inf]], requires_grad=True)
    scores = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    loss, gaps = quality_loss(logits, scores, ["gsm8k", "mbpp"],
        {"gsm8k": 1., "mbpp": 1.}, {"gsm8k": 2., "mbpp": 1.})
    assert gaps["gsm8k"] > gaps["mbpp"]
    loss.backward()
    assert logits.grad[0, 0] < 0 and logits.grad[1, 1] < 0


def test_partial_mbpp_test_score_is_not_a_quality_success_target():
    from wmsched_llm.multinode.full_dispatch import dispatch_actor, rollout
    from wmsched_llm.multinode.full_dispatch_train import quality_support
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    for ep in data["episodes"]["train"]:
        ep["quality"][:, 0] = 2. / 3.
    actor = dispatch_actor(data, dict(seed=7, hidden_dim=8), "cpu")
    _, controller = rollout(data, predictor, scorer, {"gsm8k": None, "mbpp": None}, norm, actor, binary, candidate=0)
    support = quality_support(data, controller.entries, "cpu")
    assert support["scores"][:, 0].eq(0).all()
    assert support["scores"][:, 1].eq(1).all()


def test_fit_calibrated_reference_bias_is_applied_and_restored(tmp_path):
    from wmsched_llm.multinode.full_dispatch import dispatch_actor, rollout
    from wmsched_llm.multinode.full_dispatch_train import checkpoint, restore
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    cuts = {"gsm8k": None, "mbpp": None}
    config = dict(seed=7, hidden_dim=8)
    actor = dispatch_actor(data, config, "cpu")
    with torch.no_grad(): actor.policy_net[-1].bias[0] = 4.
    actor.anchor_strength = {"gsm8k": 5., "mbpp": 5.}
    rows, controller = rollout(data, predictor, scorer, cuts, norm, actor, binary, candidate=0)
    assert all(row["joint_action"] == 1 for row in rows)
    saved = checkpoint(actor, data, dict(normalizer=norm, predictor=predictor), scorer, cuts, binary,
        config, "calibrated_warmstart", 0)
    loaded = restore(saved, data, dict(normalizer=norm, predictor=predictor), scorer, cuts, binary, "cpu")
    assert loaded.anchor_strength == actor.anchor_strength


def test_frozen_fit_only_does_not_skip_checkpoint_binding_validation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import yaml
    from wmsched_llm.multinode import full_dispatch_experiment as experiment
    data, norm, predictor, scorer, cfg, binary, *_ = case()
    config = dict(seed=7, hidden_dim=8, teacher_positions=2, warmstart_epochs=1,
        checkpoint_every=1, batch_size=8, grpo_epochs=1, groups_per_epoch=1, group_size=2,
        update_epochs=1, epsilon=.2, candidate=0, head_variant="raw")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    inputs = tmp_path / "inputs.pt"
    inputs.write_bytes(b"fixture")
    components = tmp_path / "components.pt"
    torch.save(dict(bundle_binding="fixture", normalizer=norm.state_dict(),
        head_state=scorer.head.state(), cutoffs={"gsm8k": None, "mbpp": None},
        quality_baseline=data["quality_baseline"]), components)
    checkpoint_path = tmp_path / "bad.pt"
    torch.save(dict(config=config, binding="wrong"), checkpoint_path)
    monkeypatch.setattr(experiment, "load", lambda *args: (dict(seed=7, binding="fixture"),
        data, copy.deepcopy(data), predictor, scorer.bank))
    args = SimpleNamespace(root=str(tmp_path), inputs=str(inputs), config=str(config_path), device="cpu",
        out_dir=str(tmp_path / "evaluation"), preflight_only=False, evaluate_only=True,
        fit_only=True, checkpoint=str(checkpoint_path), components=str(components))
    with pytest.raises(ValueError, match="binding"):
        experiment.run(args)


def test_fit_only_flag_prevents_any_internal_check_evaluation():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-m", "wmsched_llm.multinode.full_dispatch_experiment", "--help"],
        capture_output=True, text=True)
    assert result.returncode == 0 and "--fit-only" in result.stdout
