import pytest
import torch


def test_return_to_go_excludes_already_observed_past_rewards():
    from wmsched_llm.multinode.routing import training_returns, reward
    rows = [dict(dataset='gsm8k', joint_satisfied=q, quality=q, latency_s=1., deadline_s=10.)
            for q in (1., 0., 1.)]
    values = training_returns(rows, credit='return_to_go')
    assert values == pytest.approx([sum(map(reward, rows))/3,
                                  sum(map(reward, rows[1:]))/3, reward(rows[2])/3])
    changed = [dict(row) for row in rows]
    changed[0]['quality'] = 0.
    assert training_returns(changed, credit='return_to_go')[1:] == values[1:]


def test_return_to_go_includes_train_quality_penalties_without_rewriting_metrics():
    from wmsched_llm.multinode.routing import training_returns, reward
    from wmsched_llm.multinode.service_quality import QualityConstraint
    c = QualityConstraint(dict(targets={'mbpp': .75}, frequencies={'mbpp': 1.}, counts={'mbpp': 4}))
    rows = [dict(dataset='mbpp', joint_satisfied=q, quality=q, latency_s=1., deadline_s=10.)
            for q in (0., 1.)]
    values = training_returns(rows, credit='return_to_go', quality_constraint=c)
    assert values[0] == pytest.approx((sum(map(reward, rows))+.25-.75)/2)
    assert values[1] == pytest.approx((reward(rows[1])+.25)/2)
    assert rows[0]['quality'] == 0.
    assert training_returns(rows, credit='trajectory', quality_constraint=c) == pytest.approx([values[0]]*2)


def test_return_to_go_groups_match_request_position_across_sampled_trajectories(monkeypatch):
    import wmsched_llm.multinode.routing as r
    def fake_rollout(*args, **kwargs):
        rows = [dict(dataset='gsm8k', joint_satisfied=q, quality=q, latency_s=1., deadline_s=10.)
                for q in (1., 0., 1.)]
        return rows, dict(states=torch.zeros(3, 2))
    monkeypatch.setattr(r, 'rollout', fake_rollout)
    config = dict(group_size=4, credit_assignment='return_to_go')
    _, batch = r.collect_groups(None, None, [dict(), dict()], None, None, config, method='analytic', seed=2026)
    assert batch['group_ids'].tolist() == [0, 1, 2]*4+[3, 4, 5]*4
    assert batch['rewards'][:3].unique().numel() > 1
