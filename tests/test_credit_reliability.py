import copy

import pandas as pd
import pytest
import torch


def test_supported_delta_blocks_optimistic_credit_and_is_committed_consistently():
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget
    ledger = PredictedQualityBudget(['gsm8k'], fraction=1.)
    quality = torch.tensor([.95, .8, 0.])
    allowed = torch.tensor([True, True, False])
    bounds = torch.tensor([-.1, 0., -1.])
    mask = ledger.prepare('gsm8k', 0, quality, allowed, 1, delta_lower=bounds)
    assert mask.tolist() == [False, True, False]
    audit = ledger.commit('gsm8k', 0, 1)
    assert audit['quality_budget_after'] == 0
    assert audit['quality_budget_credit_mode'] == 'train_oof_supported_delta'
    assert audit['quality_budget_point_delta'] == 0
    mask = ledger.prepare('gsm8k', 1, quality, allowed, 1,
        delta_lower=torch.tensor([.05, 0., -1.]))
    assert mask[0]
    audit = ledger.commit('gsm8k', 1, 0)
    assert audit['quality_budget_delta'] == pytest.approx(.05)
    assert audit['quality_budget_point_delta'] == pytest.approx(.15)


def test_invalid_and_changed_bounds_fail_closed():
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget
    q, allowed = torch.tensor([.9, .8]), torch.ones(2, dtype=torch.bool)
    for bad in ([.2, 0.], [.05, .01], [float('nan'), 0.], [-2., 0.]):
        ledger = PredictedQualityBudget(['gsm8k'], fraction=1.)
        with pytest.raises(ValueError, match='delta|bound'):
            ledger.prepare('gsm8k', 0, q, allowed, 1, delta_lower=torch.tensor(bad))
    ledger = PredictedQualityBudget(['gsm8k'], fraction=1.)
    ledger.prepare('gsm8k', 0, q, allowed, 1, delta_lower=torch.tensor([.05, 0.]))
    with pytest.raises(RuntimeError, match='changed'):
        ledger.prepare('gsm8k', 0, q, allowed, 1, delta_lower=torch.tensor([.04, 0.]))


def test_unsupported_delta_stays_blocked_after_credit_accumulates():
    from wmsched_llm.multinode.quality_budget import PredictedQualityBudget

    ledger = PredictedQualityBudget(['gsm8k'], fraction=1.)
    quality = torch.tensor([1., 0.])
    allowed = torch.ones(2, dtype=torch.bool)
    for token in range(5):
        mask = ledger.prepare('gsm8k', token, quality, allowed, 1,
            delta_lower=torch.tensor([.25, 0.]))
        assert mask.tolist() == [True, True]
        ledger.commit('gsm8k', token, 0)
    assert ledger.balances['gsm8k'] > 1.
    mask = ledger.prepare('gsm8k', 5, quality, allowed, 1,
        delta_lower=torch.tensor([-1., 0.]))
    assert mask.tolist() == [False, True]


def sample_rows(n=100, gains=80):
    return [dict(task='mbpp', request=str(i), view=0, candidate=0, reference=1,
        predicted_delta=.2, actual_delta=1. if i < gains else 0.) for i in range(n)]


def test_rule_counts_unique_train_requests_and_rejects_excluded_labels():
    from wmsched_llm.multinode.credit_reliability import CreditReliability
    rows = sample_rows()
    keys = {('mbpp', str(i)) for i in range(100)}
    one = CreditReliability.fit(pd.DataFrame(rows), keys)
    repeated = CreditReliability.fit(pd.DataFrame(rows*3), keys)
    assert one.state() == repeated.state()
    assert one.positive_cells == 1
    delta = one.query('mbpp', 0, torch.tensor([1., .8, 0.]), 1)
    assert 0 < delta[0] <= .2
    assert delta[1] == 0 and delta[2] == -1
    with pytest.raises(ValueError, match='TRAIN|excluded'):
        CreditReliability.fit(pd.DataFrame(rows+[dict(rows[0], request='excluded')]), keys)


def test_rule_rejects_fractional_candidate_and_reference_ids():
    from wmsched_llm.multinode.credit_reliability import CreditReliability

    keys = {('mbpp', '0')}
    for field in ('candidate', 'reference'):
        bad = dict(sample_rows(1)[0], **{field: .5})
        with pytest.raises(ValueError, match='Invalid TRAIN'):
            CreditReliability.fit(pd.DataFrame([bad]), keys)


def test_unsupported_or_rare_cells_cannot_fund_credit_and_state_is_checked():
    from wmsched_llm.multinode.credit_reliability import CreditReliability
    rows = sample_rows(19, 19)
    keys = {('mbpp', str(i)) for i in range(19)}
    rule = CreditReliability.fit(pd.DataFrame(rows), keys)
    assert rule.positive_cells == 0
    assert rule.query('mbpp', 0, torch.tensor([1., .8]), 1).tolist() == [-1., 0.]
    state = rule.state()
    restored = CreditReliability.from_state(state)
    assert restored.state() == state
    changed = copy.deepcopy(state)
    changed['cells'][0]['score'] = .8
    with pytest.raises(ValueError, match='state|score|binding'):
        CreditReliability.from_state(changed)


def test_enabled_runtime_requires_bounds_and_legacy_mode_remains_unchanged():
    from tests.test_quality_action_guard import case
    from wmsched_llm.multinode.routing import quality_action_mask
    data, config, session, forecast = case()
    config.update(quality_guard_scope='predicted_budget', quality_budget_fraction=1.,
        credit_reliability=True)
    with pytest.raises(ValueError, match='reliability|bound'):
        quality_action_mask(session, data, forecast, config)
    config['credit_reliability'] = False
    mask, _ = quality_action_mask(session, data, forecast, config)
    assert mask.any()


def test_credit_flag_rejects_incompatible_guard_scope():
    from tests.test_quality_action_guard import case

    from wmsched_llm.multinode.routing import quality_action_mask

    data, config, session, forecast = case()
    config.update(quality_guard=True, quality_guard_scope='predicted_dominance',
        credit_reliability=True)
    with pytest.raises(ValueError, match='credit_reliability|predicted_budget'):
        quality_action_mask(session, data, forecast, config)


def test_inner_oof_never_trains_on_its_own_heldout_labels():
    from wmsched_llm.multinode.credit_fit import inner_oof_predictions
    keys = [('gsm8k', str(i)) for i in range(6)]
    features = torch.zeros(6, 10)
    features[:, 1] = torch.arange(6.)
    features[:, 3:8] = .2
    packed = dict(keys=keys, features=features, probe_features=features.clone(),
        probe_available=torch.zeros(6, dtype=torch.bool),
        targets=torch.tensor([[1., 0., 1., 1.], [0., 1., 0., 1.]]*3))
    plan = [dict(refit=[2, 3, 4, 5], holdout=[0, 1]),
        dict(refit=[0, 1, 4, 5], holdout=[2, 3]), dict(refit=[0, 1, 2, 3], holdout=[4, 5])]
    cfg = dict(seed=2026, learning_rate=.001, weight_decay=0., batch_size=8,
        epochs=2, patience=2, pairwise_loss_weight=0.)
    first, audit = inner_oof_predictions(packed, plan, [0, 0, 0], cfg)
    changed = copy.deepcopy(packed)
    changed['targets'][:2] = 1-changed['targets'][:2]
    second, _ = inner_oof_predictions(changed, plan, [0, 0, 0], cfg)
    assert torch.equal(first[:2], second[:2])
    assert torch.isfinite(first).all() and first.shape == (6, 2, 4)
    assert len(audit) == 3
    bad = copy.deepcopy(plan)
    bad[0]['refit'].append(0)
    with pytest.raises(ValueError, match='overlap|partition'):
        inner_oof_predictions(packed, bad, [0, 0, 0], cfg)


def test_supported_rule_flows_through_real_teacher_grpo_and_frozen_restore(tmp_path):
    from tests.test_multinode_residual import prepared
    from wmsched_llm.multinode import routing
    from wmsched_llm.multinode.alignment import checkpoint_binding, fit_actor, restore_actor
    from wmsched_llm.multinode.credit_reliability import CreditReliability, ReliablePredictor
    from wmsched_llm.world_model.features import RunningNormalizer
    torch.set_num_threads(1)
    data = prepared()
    template = data['episodes']['train'][0]
    episodes = []
    for i in range(20):
        ep = copy.deepcopy(template)
        ep['request_ids'] = [f'{i}_{key}' for key in ep['request_ids']]
        ep['quality'][:, 0] = 0.
        ep['quality'][:, 1] = 1.
        episodes.append(ep)
    data['episodes'] = dict(train=episodes)
    keys = {key for ep in episodes for key in zip(ep['datasets'], ep['request_ids'])}
    class Source:
        checkpoint_hash = 'fixture-new-head'
        fold = 0
        def __init__(self):
            self.keys = keys
        def fork(self):
            return copy.copy(self)
        def predict(self, session):
            return dict(routing.analytic_forecast(session, data), quality_prob=torch.tensor([.6, .8, 0.]))
        def commit(self, action, feedback):
            pass
    rows = [dict(task=task, request=request, view=0, candidate=1, reference=0,
        predicted_delta=.2, actual_delta=1.) for task, request in keys]
    rule = CreditReliability.fit(pd.DataFrame(rows), keys)
    predictor = ReliablePredictor(Source(), rule, data['quality_baseline'])
    n = len(data['state_names'])
    normalizer = RunningNormalizer(n)
    normalizer.fit(data['batches']['train']['state'].reshape(-1, n))
    restored = dict(normalizer=normalizer, risk_models=None,
        saved=dict(normalizer=dict(dimension=n, mean=normalizer.mean, std=normalizer.std)))
    cfg = dict(seed=7, method='rssm', hidden_dim=8, clip_ratio=.2, kl_coef=.01, enable_probe=False,
        quality_guard=True, quality_guard_scope='predicted_budget', quality_budget_fraction=1.,
        credit_reliability=True, teacher_quality_source='world_model', teacher_score_prior=True,
        quality_dual_initial=1., teacher_quality_calibration_rounds=8,
        epochs=1, episodes_per_epoch=1, group_size=4, update_epochs=2,
        learning_rate=.003, exploration_epsilon=.2, credit_assignment='return_to_go')
    actor, initial, teacher, saved = fit_actor(restored, data, predictor, cfg, tmp_path, 'cpu')
    assert saved['credit_reliability_state'] == rule.state()
    altered = copy.deepcopy(saved)
    altered['credit_reliability_state'] = CreditReliability.fit(pd.DataFrame([
        dict(row, actual_delta=-1.) for row in rows]), keys).state()
    altered['binding'] = checkpoint_binding(altered)
    with pytest.raises(ValueError, match='credit|binding'):
        restore_actor(altered, predictor, data, 'cpu')
    fresh, norm, risks, frozen_teacher, config = restore_actor(saved, predictor, data, 'cpu')
    kwargs = dict(method='rssm', sampling=False, seed=7, enable_probe=False,
        risk_models=None, teacher_quality_state=teacher)
    left, _ = routing.rollout(actor, data, episodes[:1], predictor, normalizer, cfg, **kwargs)
    right, _ = routing.rollout(fresh, data, episodes[:1], predictor, norm, config, **kwargs)
    assert [r['joint_action'] for r in left] == [r['joint_action'] for r in right]
    assert all(r['quality_budget_credit_mode'] == 'train_oof_supported_delta' for r in left)
    assert all(r['quality_budget_delta'] <= r['quality_budget_point_delta']+1e-12 for r in left)
