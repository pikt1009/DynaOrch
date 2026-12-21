import copy

import pytest
import torch


def test_partition_keeps_repeated_requests_and_all_candidate_outcomes_together():
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk_transfer import partition_views
    data, *_ = case()
    keys = sorted({key for ep in data["episodes"]["train"]
        for key in zip(ep["datasets"], ep["request_ids"])})
    plan = dict(fit_keys=keys[::2], holdout_keys=keys[1::2])
    fit, holdout = partition_views(data, plan)
    for view, expected in ((fit, set(keys[::2])), (holdout, set(keys[1::2]))):
        found = {key for ep in view["episodes"]["train"]
            for key in zip(ep["datasets"], ep["request_ids"])}
        assert found == expected
        assert set(view["episodes"]) == {"train"}
        for ep in view["episodes"]["train"]:
            assert ep["quality"].shape[1] == data["episodes"]["train"][0]["quality"].shape[1]
    with pytest.raises(ValueError, match="overlap"):
        partition_views(data, dict(fit_keys=keys, holdout_keys=keys[:1]))


def test_exact_branches_follow_current_actor_and_do_not_mutate_source_or_actor():
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk_transfer import collect_branches
    data, norm, predictor, scorer, config, actor, references, constraint = case()
    before = copy.deepcopy(data)
    weights = copy.deepcopy(actor.state_dict())
    corpus = collect_branches(actor, data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.},
        norm, references, constraint, budget=4, seed=7, candidate=0)
    assert len(corpus["events"]) == 4
    assert corpus["returns"].shape == (4, 2)
    assert corpus["shared_prefix_verified"]
    assert {event["phase"] for event in corpus["events"]} == {0, 1}
    assert all(torch.equal(actor.state_dict()[key], value) for key, value in weights.items())
    assert torch.equal(data["episodes"]["train"][0]["quality"],
        before["episodes"]["train"][0]["quality"])
    with torch.no_grad():
        actor.policy_net[-1].bias.copy_(torch.tensor([1., -1.]))
    changed = collect_branches(actor, data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.},
        norm, references, constraint, budget=8, seed=7, candidate=0)
    assert all(event["phase"] == 0 for event in changed["events"])
    assert changed["source_actor_sha256"] != corpus["source_actor_sha256"]


def test_future_labels_change_branch_values_but_not_reachable_inputs():
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.alignment import reference_rollout
    from wmsched_llm.multinode.probe_risk_transfer import collect_branches
    data, norm, predictor, scorer, config, actor, references, constraint = case()
    args = (actor, data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.}, norm)
    before = collect_branches(*args, references, constraint, budget=8, seed=7, candidate=0)
    data["episodes"]["train"][0]["quality"][-1] = 0.
    anchors = reference_rollout(data, data["episodes"]["train"])
    references = {index: [row for row in anchors if row["episode"] == index]
        for index in range(len(data["episodes"]["train"]))}
    after = collect_branches(*args, references, constraint, budget=8, seed=7, candidate=0)
    assert before["events"] == after["events"]
    assert torch.equal(before["states"], after["states"])
    assert not torch.equal(before["returns"], after["returns"])


def test_quality_gate_does_not_cancel_task_losses_or_ignore_uncertainty():
    from wmsched_llm.multinode.probe_risk_transfer import passes_gate
    good = dict(quality={task: dict(sum=0., ci95=[0., 0.]) for task in ("gsm8k", "mbpp")},
        joint=dict(sum=2., ci95=[.001, .02]), mean_latency_delta=-1., p95_latency_delta=-1.)
    assert passes_gate([good, good])
    bad = copy.deepcopy(good)
    bad["quality"]["gsm8k"] = dict(sum=-1., ci95=[-.1, 0.])
    bad["quality"]["mbpp"] = dict(sum=10., ci95=[0., .2])
    assert not passes_gate([bad, good])
    bad = copy.deepcopy(good)
    bad["joint"]["ci95"][0] = 0.
    assert not passes_gate([bad, good])
    assert not passes_gate([])


def test_refitted_statistics_ignore_excluded_request_labels_and_context():
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk_transfer import partition_views, fit_components
    data, norm, predictor, scorer, *_ = case()
    keys = sorted(scorer.bank["keys"])
    plan = dict(fit_keys=keys[:2], holdout_keys=keys[2:])
    fit, _ = partition_views(data, plan)
    first = fit_components(fit, predictor, scorer.bank, variant="raw", candidate=0)
    changed = copy.deepcopy(data)
    for ep in changed["episodes"]["train"]:
        for index, key in enumerate(zip(ep["datasets"], ep["request_ids"])):
            if key in set(keys[2:]):
                ep["quality"][index] = 0.
                ep["context"][index, 7] = 1000.
    other, _ = partition_views(changed, plan)
    second = fit_components(other, predictor, scorer.bank, variant="raw", candidate=0)
    assert first["scorer"].head.state() == second["scorer"].head.state()
    assert first["cutoffs"] == second["cutoffs"]
    for key in ("mean", "std"):
        assert torch.equal(getattr(first["normalizer"], key), getattr(second["normalizer"], key))


def test_drift_audit_separates_state_changes_from_teacher_label_changes():
    from wmsched_llm.multinode.probe_risk_transfer import corpus_drift
    events = [dict(episode=0, step=index, phase=0) for index in range(2)]
    before = dict(events=events, states=torch.tensor([[0., 0.], [1., 0.]]),
        returns=torch.tensor([[0., 1.], [1., 0.]]))
    after = dict(events=events, states=torch.tensor([[0., 0.], [2., 0.]]),
        returns=torch.tensor([[0., 1.], [0., 1.]]))
    report = corpus_drift(before, after)
    assert report["common_events"] == 2
    assert report["changed_states"] == 1
    assert report["changed_preferences"] == 1


def test_bounded_training_retains_initializer_and_never_uses_holdout(tmp_path):
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk_transfer import train_warmstart
    data, norm, predictor, scorer, config, actor, references, constraint = case()
    restored = dict(normalizer=norm, predictor=predictor)
    result = train_warmstart(data, restored, scorer, {"gsm8k": 0., "mbpp": 0.},
        config, dict(rounds=2, events_per_round=4, gradient_steps_per_round=2,
            learning_rate=.001), refresh=True, candidate=0)
    assert result["optimizer_steps"] == 4
    assert len(result["corpora"]) == 2
    assert result["history"][0]["stage"] == 0
    assert result["selected_quality"]["satisfied"]
    assert result["training_keys"] == sorted(scorer.bank["keys"])
    assert result["holdout_used"] is False


def test_cpu_experiment_records_all_controls_and_never_declares_a_null_gain_pass(tmp_path):
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk_transfer_run import experiment
    data, norm, predictor, scorer, config, *_ = case()
    keys = sorted(scorer.bank["keys"])
    plan = dict(seed=7, fit_keys=keys[:2], holdout_keys=keys[2:], head_variant="raw",
        warmstart=dict(rounds=2, events_per_round=4, gradient_steps_per_round=2, learning_rate=.001),
        grpo=dict(epochs=1, decision_groups_per_epoch=2, group_size=2, update_epochs=1))
    report = experiment(data, dict(predictor=predictor, normalizer=norm), scorer.bank,
        plan, tmp_path, initializer_binding="fixture", candidate=0)
    assert set(report["holdout"]) == {"quality_first", "initializer_fit_rebuilt", "static_warmstart",
        "static_warmstart_grpo", "current_policy_aggregation_grpo", "aggregation_disabled"}
    assert not report["internal_holdout_pass"]
    assert not report["paper_effect_established"]
    assert not report["reserved_scored"]
    assert report["frozen_restore_verified"]
    assert (tmp_path / "summary.json").is_file()


def test_stateful_predictor_and_fifo_branches_are_order_independent():
    from tests.test_probe_risk_groups import case
    from wmsched_llm.multinode.probe_risk_transfer import collect_branches
    data, norm, base, scorer, config, actor, references, constraint = case()
    class StatefulPredictor:
        def __init__(self):
            self.commits = 0
        def fork(self):
            return StatefulPredictor()
        def predict(self, session):
            forecast = base.predict(session)
            forecast["latency_s"] = forecast["latency_s"] + self.commits * .01
            return forecast
        def commit(self, action, feedback):
            self.commits += 1
    predictor = StatefulPredictor()
    args = (actor, data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.}, norm, references, constraint)
    first = collect_branches(*args, budget=4, seed=7, candidate=0)
    reversed_events = list(reversed(first["events"]))
    second = collect_branches(*args, budget=4, seed=7, candidate=0, events=reversed_events)
    assert predictor.commits == 0
    assert torch.equal(first["states"], second["states"].flip(0))
    assert torch.equal(first["returns"], second["returns"].flip(0))
    with pytest.raises(ValueError, match="Unreachable"):
        collect_branches(*args, budget=4, seed=7, candidate=0,
            events=[dict(episode=0, step=999, phase=0)])
