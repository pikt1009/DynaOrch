"""Small TRAIN-only paired-quality heads over observable probe features."""
from __future__ import annotations

import copy
import math

import numpy as np


PROTOCOL = 'raw_probe_relative_risk_v1'
CUTOFFS = (-.10, -.05, -.02, 0., .02, .05, .10)


def raw_statistics(row):
    text = row.get('probe_prefix')
    entropy, confidence, tokens = (row.get(name) for name in
        ('mean_normalized_entropy', 'mean_confidence', 'output_tokens'))
    if (not isinstance(text, str) or any(type(value) not in (int, float)
            or not math.isfinite(value) for value in (entropy, confidence, tokens))
            or not 0 <= entropy <= 1 or not 0 <= confidence <= 1
            or not 0 <= tokens <= 20):
        raise ValueError('Invalid observable raw probe statistics')
    size, lower = max(len(text), 1), text.lower()
    return np.array([entropy, confidence, tokens/20.,
        min(math.log1p(len(text))/math.log1p(512), 1.),
        sum(char.isdigit() for char in text)/size,
        text.count('\n')/size, sum(char in '{}[]=():' for char in text)/size,
        sum(char.isalpha() for char in text)/size,
        float('def ' in lower), float('import ' in lower),
        float('return ' in lower), float('answer' in lower)], dtype=np.float64)


class NumericRisk:
    def __init__(self, state):
        self._state = copy.deepcopy(state)
        self.mean, self.std = (np.asarray(state[k], dtype=float) for k in ('mean', 'std'))
        self.coef, self.intercept = (np.asarray(state[k], dtype=float) for k in ('coef', 'intercept'))
        self.classes = np.asarray(state['classes'])
        if (state.get('protocol') != PROTOCOL or self.mean.ndim != 1
                or self.std.shape != self.mean.shape or self.coef.ndim != 2
                or self.coef.shape != (len(self.classes), len(self.mean))
                or self.intercept.shape != (len(self.classes),)
                or not 1 <= len(self.classes) <= 3 or self.classes.dtype.kind not in 'iu'
                or not np.array_equal(self.classes, np.unique(self.classes))
                or not np.isin(self.classes, [0,1,2]).all()
                or any(not np.isfinite(v).all() for v in (self.mean,self.std,self.coef,self.intercept))
                or (self.std <= 0).any()):
            raise ValueError('Invalid numeric probe-risk state')

    @classmethod
    def fit(cls, features, targets):
        from sklearn.linear_model import LogisticRegression

        x, y = np.asarray(features, dtype=float), np.asarray(targets)
        if (x.ndim != 2 or len(x) == 0 or y.shape != (len(x),)
                or not np.isfinite(x).all() or not np.isin(y, [0,1,2]).all()):
            raise ValueError('Invalid TRAIN numeric risk rows')
        mean, std = x.mean(0), x.std(0).clip(.01)
        classes = np.unique(y).astype(int)
        if len(classes) == 1:
            coef, intercept = np.zeros((1,x.shape[1])), np.zeros(1)
        else:
            model = LogisticRegression(C=.1, max_iter=500, solver='lbfgs')
            model.fit((x-mean)/std, y)
            classes, coef, intercept = model.classes_.astype(int), model.coef_, model.intercept_
            if len(classes) == 2:
                coef = np.concatenate((-coef/2., coef/2.))
                intercept = np.concatenate((-intercept/2., intercept/2.))
        return cls(dict(protocol=PROTOCOL, mean=mean.tolist(), std=std.tolist(),
            coef=coef.tolist(), intercept=intercept.tolist(), classes=classes.tolist()))

    def state(self):
        return copy.deepcopy(self._state)

    @classmethod
    def from_state(cls, state):
        return cls(state)

    def probabilities(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError('Invalid numeric probe-risk query')
        logits = (x-self.mean)/self.std @ self.coef.T+self.intercept
        logits -= logits.max(1, keepdims=True)
        local = np.exp(logits); local /= local.sum(1, keepdims=True)
        result = np.zeros((len(x),3))
        result[:,self.classes] = local
        return result


def oof_risk(features, targets, plan):
    x, y = np.asarray(features), np.asarray(targets)
    if x.ndim != 2 or y.shape != (len(x),) or len(plan) != 3:
        raise ValueError('Three explicit TRAIN inner folds required')
    universe, seen = set(range(len(x))), set()
    result, folds = np.full((len(x),3), np.nan), np.full(len(x), -1, dtype=int)
    for number, item in enumerate(plan):
        fit, holdout = item['refit'], item['holdout']
        a, b = set(fit), set(holdout)
        if (not a or not b or a & b or a | b != universe or seen & b
                or len(a) != len(fit) or len(b) != len(holdout)):
            raise ValueError('Inner TRAIN/holdout partition overlap or mismatch')
        seen.update(b)
        head = NumericRisk.fit(x[fit], y[fit])
        result[holdout], folds[holdout] = head.probabilities(x[holdout]), number
    if seen != universe or not np.isfinite(result).all():
        raise ValueError('Incomplete TRAIN inner-OOF predictions')
    return result, folds


def select_cutoff(scores, deltas, folds, keys, training_keys, task):
    scores, deltas, folds = map(np.asarray, (scores,deltas,folds))
    n = len(keys)
    if (len(set(keys)) != n or not set(keys).issubset(set(training_keys))
            or any(v.shape != (n,) for v in (scores,deltas,folds))
            or not np.isfinite(scores).all() or not np.isin(deltas, [-1.,0.,1.]).all()
            or not np.isin(folds, [0,1,2]).all()):
        raise ValueError('Unique explicit TRAIN request scores required')
    tasks = np.array([key[0] for key in keys])
    best = dict(cutoff=None, support=0, inner_support=[0,0,0],
        inner_quality_deltas=[0.,0.,0.])
    for cutoff in CUTOFFS:
        selected = (tasks == task) & (scores >= cutoff)
        support = [int((selected & (folds == k)).sum()) for k in range(3)]
        delta = [float(deltas[selected & (folds == k)].sum()) for k in range(3)]
        if (sum(support) >= 20 and min(support) >= 5 and min(delta) >= 0
                and sum(support) > best['support']):
            best = dict(cutoff=cutoff, support=sum(support), inner_support=support,
                inner_quality_deltas=delta)
    return best
