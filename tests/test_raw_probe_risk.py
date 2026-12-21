import copy

import numpy as np
import pytest


def test_raw_statistics_are_observable_and_ignore_scores():
    from wmsched_llm.multinode.probe_risk import raw_statistics
    row = dict(probe_prefix='def f(x):\n    return x', mean_normalized_entropy=.03,
        mean_confidence=.8, output_tokens=20, task_score=0.)
    first = raw_statistics(row)
    row['task_score'] = 1.
    assert np.array_equal(first, raw_statistics(row))
    assert first.shape == (12,) and np.isfinite(first).all()
    with pytest.raises(ValueError, match='probe'):
        raw_statistics(dict(row, mean_confidence=float('nan')))


def test_oof_scaling_and_model_do_not_read_own_holdout_labels():
    from wmsched_llm.multinode.probe_risk import oof_risk, NumericRisk
    x = np.random.default_rng(7).normal(size=(60, 4))
    y = np.tile([0, 1, 2], 20)
    plan = [dict(refit=list(range(20,60)), holdout=list(range(20))),
        dict(refit=list(range(20))+list(range(40,60)), holdout=list(range(20,40))),
        dict(refit=list(range(40)), holdout=list(range(40,60)))]
    first, folds = oof_risk(x, y, plan)
    changed = y.copy(); changed[:20] = (changed[:20]+1)%3
    second, _ = oof_risk(x, changed, plan)
    assert np.array_equal(first[:20], second[:20])
    assert set(folds) == {0,1,2}
    model = NumericRisk.fit(x, y)
    restored = NumericRisk.from_state(model.state())
    assert np.array_equal(model.probabilities(x), restored.probabilities(x))
    broken = copy.deepcopy(model.state()); broken['std'][0] = 0
    with pytest.raises(ValueError, match='state'):
        NumericRisk.from_state(broken)


def test_cutoff_requires_each_inner_fold_and_distinct_train_keys():
    from wmsched_llm.multinode.probe_risk import select_cutoff
    keys = [('gsm8k', str(i)) for i in range(60)]
    folds = np.repeat(np.arange(3), 20)
    score = np.tile([.03]*10+[0.]*10, 3)
    delta = np.tile([0.]*10+[-1.]+[0.]*9, 3)
    selected = select_cutoff(score, delta, folds, keys, set(keys), 'gsm8k')
    assert selected['cutoff'] == .02 and selected['support'] == 30
    assert selected['inner_quality_deltas'] == [0.,0.,0.]
    unsafe = delta.copy(); unsafe[0] = -1.
    assert select_cutoff(score, unsafe, folds, keys, set(keys), 'gsm8k')['cutoff'] is None
    with pytest.raises(ValueError, match='TRAIN|unique'):
        select_cutoff(score, delta, folds, keys, set(keys[1:]), 'gsm8k')


def test_post_probe_adapter_rejects_early_feature_access():
    from types import SimpleNamespace
    from wmsched_llm.multinode.probe_risk_runtime import PostProbeRisk

    class Unreadable:
        def __getitem__(self, key):
            raise AssertionError('Raw features were read before probe success')
    scorer = PostProbeRisk(dict(keys=[('gsm8k','r')],raw=Unreadable()),None,'raw')
    session = SimpleNamespace(env=SimpleNamespace(cursor=0,probed=set()))
    with pytest.raises(RuntimeError,match='successful probe'):
        scorer.score(session)


def test_runtime_charges_probe_and_timeout_cannot_use_raw_signal():
    import torch
    from tests.test_multinode_routing import setup
    from wmsched_llm.multinode.probe_risk_runtime import risk_rollout

    data, _, _, _ = setup()
    data['quality_baseline'] = {'gsm8k':[.5,.9,0.], 'mbpp':[.5,.9,0.]}
    episode = copy.deepcopy(data['episodes']['validation'][0])
    episode['private_requests'] = [False]*len(episode['context'])
    episode['context'][:,9] = 100.
    episode['probe_latency_s'][:] = .5
    data['catalog']['max_probe_fraction'] = 1.
    class Predictor:
        def fork(self):
            return self
        def predict(self, session):
            return dict(latency_s=torch.tensor([1.,10.,0.]))
        def commit(self, action, feedback):
            pass
    class Scorer:
        calls = 0
        def score(self, session):
            assert session.env.cursor in session.env.probed
            self.calls += 1
            return .5
    scorer = Scorer()
    rows = risk_rollout(data,[episode],Predictor(),scorer,
        {'gsm8k':0.,'mbpp':0.},candidate=0)
    assert scorer.calls > 0
    assert sum(row['probe_s'] for row in rows) > 0
    assert all(row['latency_s'] >= row['probe_s'] for row in rows)
    episode['probe_latency_s'][:] = 100.
    timedout = Scorer()
    rows = risk_rollout(data,[episode],Predictor(),timedout,
        {'gsm8k':0.,'mbpp':0.},candidate=0)
    assert timedout.calls == 0
    assert all(row['joint_action'] == 1 for row in rows)
    assert sum(row['probe_s'] for row in rows) > 0
