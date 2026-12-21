import copy

import pytest
import torch


def fixture():
    from tests.test_probe_risk_groups import case
    return case()


def test_observing_dispatch_preserves_all_deterministic_rows_and_weights():
    from wmsched_llm.multinode.probe_risk_opportunity import observed_rollout
    from wmsched_llm.multinode.probe_risk_runtime import risk_rollout
    from wmsched_llm.multinode.probe_risk_grpo import RiskController
    data, norm, predictor, scorer, cfg, actor, *_ = fixture()
    before = copy.deepcopy(actor.state_dict())
    cuts = {"gsm8k": 0., "mbpp": 0.}
    direct = risk_rollout(data, data["episodes"]["train"], predictor, scorer, cuts,
        candidate=0, controller=RiskController(actor, norm, sampling=False, seed=7, epsilon=0.))
    rows, events = observed_rollout(data, predictor, scorer, cuts, actor, norm, candidate=0)
    for left, right in zip(rows, direct):
        for key in ("joint_action", "quality", "latency_s", "probe_s", "probe_status"):
            assert left[key] == right[key]
    assert len(events) == len(rows)
    assert all(event["chosen"] in event["legal"] for event in events)
    assert all(torch.equal(actor.state_dict()[key], value) for key, value in before.items())


def test_single_dispatch_interventions_have_same_prefix_and_never_override_masks():
    from wmsched_llm.multinode.probe_risk_opportunity import dispatch_branches, observed_rollout
    data, norm, predictor, scorer, cfg, actor, *_ = fixture()
    args = (data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.}, actor, norm)
    rows, events = observed_rollout(*args, candidate=0)
    targets = [event for event in events if len(event["legal"]) > 1][:2]
    report = dispatch_branches(*args, events=targets, candidate=0)
    assert report
    assert all(row["prefix_verified"] and row["target_state_verified"] for row in report)
    for record in report:
        assert record["action"] in record["legal"]
    invalid = dict(targets[0], legal=[len(data["actions"]) - 1])
    with pytest.raises(ValueError, match="mask|legal|state"):
        dispatch_branches(*args, events=[invalid], candidate=0)


def test_observable_events_do_not_consume_future_quality_labels():
    from wmsched_llm.multinode.probe_risk_opportunity import observed_rollout
    data, norm, predictor, scorer, cfg, actor, *_ = fixture()
    args = (predictor, scorer, {"gsm8k": 0., "mbpp": 0.}, actor, norm)
    first, events = observed_rollout(data, *args, candidate=0)
    changed = copy.deepcopy(data)
    for episode in changed["episodes"]["train"]:
        episode["quality"].zero_()
    second, new = observed_rollout(changed, *args, candidate=0)
    assert events == new
    assert [row["quality"] for row in first] != [row["quality"] for row in second]


def test_training_observer_snapshots_are_isolated_and_include_unselected_epochs(tmp_path):
    from wmsched_llm.multinode.probe_risk_grpo import fit_policy
    data, norm, predictor, scorer, cfg, actor, *_ = fixture()
    snapshots = []
    def observe(payload):
        snapshots.append(copy.deepcopy(payload))
        payload["router"]["policy_net.0.weight"].zero_()
        payload["rows"].clear()
    result, saved, history = fit_policy(data, dict(normalizer=norm, predictor=predictor),
        scorer, {"gsm8k": 0., "mbpp": 0.}, cfg, tmp_path, "cpu", candidate=0,
        epoch_observer=observe)
    assert [snapshot["epoch"] for snapshot in snapshots] == [0, 1]
    assert len(snapshots[-1]["rows"]) > 0
    assert snapshots[0]["router"]["policy_net.0.weight"].abs().sum() > 0
    assert saved["best_epoch"] in (0, 1)


def test_hindsight_branch_gains_are_not_aggregated_as_a_deployable_policy():
    from wmsched_llm.multinode.probe_risk_opportunity import opportunity_summary
    records = [dict(episode=0, step=0, action=1, chosen=0, node_changed=True,
        policy_accessible=False, delta_joint=2, delta_quality={"gsm8k": 0, "mbpp": 0},
        delta_reward=1., delta_latency_s=-1.) for _ in range(2)]
    result = opportunity_summary(records)
    assert result["sampled_positions"] == 1
    assert result["quality_preserving_joint_improving_positions"] == 1
    assert result["diagnostic_only"] and not result["candidate_promoted"]
    assert "joint_gain_sum" not in result


def test_dispatch_override_commits_the_action_actually_executed():
    from wmsched_llm.multinode.probe_risk_opportunity import dispatch_branches, observed_rollout
    data, norm, base, scorer, cfg, actor, *_ = fixture()
    class CheckedPredictor:
        def fork(self):
            return CheckedPredictor()
        def predict(self, session):
            self.session = session
            return base.predict(session)
        def commit(self, action, feedback):
            assert self.session.env.records[-1]["joint_action"] == action
    predictor = CheckedPredictor()
    args = (data, predictor, scorer, {"gsm8k": 0., "mbpp": 0.}, actor, norm)
    rows, events = observed_rollout(*args, candidate=0)
    dispatch_branches(*args, events=events[:1], candidate=0)


def test_existing_audit_directory_is_never_modified_even_on_failure(tmp_path, monkeypatch):
    import sys
    from wmsched_llm.multinode.probe_risk_opportunity_run import main
    monkeypatch.setattr(sys, "argv", ["audit", "--root", str(tmp_path),
        "--source-run", str(tmp_path), "--out-dir", str(tmp_path)])
    before = sorted(path.name for path in tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        main()
    assert sorted(path.name for path in tmp_path.iterdir()) == before
