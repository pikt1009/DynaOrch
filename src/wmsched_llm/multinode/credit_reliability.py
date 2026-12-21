"""TRAIN-OOF aggregate support scores for quality credits, not safety certificates."""
from __future__ import annotations

from bisect import bisect_right
import copy
import math
from numbers import Integral

import torch

from .session import digest


PROTOCOL = 'train_inner_oof_conservative_credit_v1'
EDGES = (-.15, 0., .05, .15)
MIN_SUPPORT = 20
Z = 1.6448536269514722


def wilson(count, total):
    if type(count) is not int or type(total) is not int or not 0 <= count <= total or total < 1:
        raise ValueError('Invalid binomial support')
    p, z2 = count/total, Z*Z
    center = (p+z2/(2*total))/(1+z2/total)
    width = Z*math.sqrt(p*(1-p)/total+z2/(4*total*total))/(1+z2/total)
    return max(0., center-width), min(1., center+width)


def support_score(n, gains, losses):
    if n < MIN_SUPPORT:
        return -1.
    return wilson(gains, n)[0]-wilson(losses, n)[1]


class CreditReliability:
    def __init__(self, state):
        state = copy.deepcopy(state)
        content = {k: v for k, v in state.items() if k != 'sha256'}
        if (state.get('protocol') != PROTOCOL or state.get('edges') != list(EDGES)
                or state.get('min_support') != MIN_SUPPORT or state.get('z') != Z
                or state.get('sha256') != digest(content)):
            raise ValueError('Credit rule state binding mismatch')
        self._cells = {}
        for cell in state['cells']:
            key = tuple(cell[k] for k in ('task', 'view', 'candidate', 'reference', 'bin'))
            n, gains, losses = (cell[k] for k in ('n', 'gains', 'losses'))
            if (key in self._cells or key[0] not in ('gsm8k', 'mbpp') or key[1] not in (0, 1)
                    or any(type(value) is not int for value in (key[2], key[3], key[4], n, gains, losses))
                    or not 0 <= key[2] < 4 or not 0 <= key[3] < 4 or key[2] == key[3]
                    or not 0 <= key[4] <= len(EDGES) or n < 1 or min(gains, losses) < 0
                    or gains+losses > n or cell['score'] != support_score(n, gains, losses)):
                raise ValueError('Invalid credit support state/score')
            self._cells[key] = cell['score']
        self._state = state

    @classmethod
    def fit(cls, frame, training_keys):
        required = ['task', 'request', 'view', 'candidate', 'reference', 'predicted_delta', 'actual_delta']
        if any(k not in frame for k in required) or frame.empty:
            raise ValueError('Nonempty explicit TRAIN paired predictions required')
        training_keys = set(training_keys)
        groups, seen = {}, {}
        for row in frame[required].itertuples(index=False, name=None):
            task, request, view, candidate, reference, predicted, actual = row
            if (task, request) not in training_keys:
                raise ValueError('Excluded/non-TRAIN label supplied to credit fitting')
            if (not all(isinstance(value, Integral) and not isinstance(value, bool)
                    for value in (view, candidate, reference))
                    or view not in (0, 1) or task not in ('gsm8k', 'mbpp')
                    or not isinstance(request, str) or not request
                    or not 0 <= candidate < 4 or not 0 <= reference < 4 or candidate == reference
                    or not math.isfinite(predicted) or not -1 <= predicted <= 1 or actual not in (-1., 0., 1.)):
                raise ValueError('Invalid TRAIN paired prediction row')
            token = (task, request, view, candidate, reference)
            value = (float(predicted), float(actual))
            if token in seen:
                if seen[token] != value:
                    raise ValueError('Conflicting duplicate TRAIN request prediction')
                continue
            seen[token] = value
            key = (task, int(view), int(candidate), int(reference), bisect_right(EDGES, predicted))
            groups.setdefault(key, []).append(actual)
        cells = []
        for key, values in sorted(groups.items()):
            n, gains, losses = len(values), sum(v > 0 for v in values), sum(v < 0 for v in values)
            cell = dict(zip(('task', 'view', 'candidate', 'reference', 'bin'), key))
            cell.update(n=n, gains=gains, losses=losses, score=support_score(n, gains, losses))
            cells.append(cell)
        state = dict(protocol=PROTOCOL, edges=list(EDGES), min_support=MIN_SUPPORT, z=Z,
            cells=cells, training_keys_sha256=digest(sorted(training_keys)),
            interpretation='aggregate Wilson heuristic; not per-request or uniform coverage')
        state['sha256'] = digest(state)
        return cls(state)

    @property
    def positive_cells(self):
        return sum(value > 0 for key, value in self._cells.items() if key[-1] >= 2)

    @property
    def reachable_cells(self):
        return sum(value >= -1e-12 for key, value in self._cells.items() if key[-1] >= 2)

    def state(self):
        return copy.deepcopy(self._state)

    @classmethod
    def from_state(cls, state):
        return cls(state)

    def query(self, task, view, quality, reference):
        q = torch.as_tensor(quality).detach().double().cpu()
        if (task not in ('gsm8k', 'mbpp') or view not in (0, 1) or q.ndim != 1
                or not 0 <= reference < len(q) or not torch.isfinite(q).all()
                or ((q < 0)|(q > 1)).any()):
            raise ValueError('Invalid causal credit query')
        point = q-q[reference]
        result = torch.full_like(q, -1.)
        for candidate in range(len(q)):
            if candidate != reference:
                key = (task, int(view), candidate, reference, bisect_right(EDGES, float(point[candidate])))
                result[candidate] = min(float(point[candidate]), self._cells.get(key, -1.))
        result[reference] = 0.
        return result


class ReliablePredictor:
    """Immutable table and head are shared; recurrent history is always forked."""
    def __init__(self, source, rule, priors):
        self.source, self.rule, self.priors = source, rule, copy.deepcopy(priors)
        self.keys, self.fold = source.keys, source.fold
        self.checkpoint_hash = digest(dict(protocol=PROTOCOL, source=source.checkpoint_hash,
            rule=rule.state()['sha256'], priors=self.priors))

    def fork(self):
        return ReliablePredictor(self.source.fork(), self.rule, self.priors)

    def predict(self, session):
        result = self.source.predict(session)
        cursor, ep = session.env.cursor, session.env.episode
        task = ep['datasets'][cursor]
        reference = int(torch.tensor(self.priors[task]).masked_fill(~session.mask(), -torch.inf).argmax())
        view = int(cursor in session.env.probed)
        return dict(result, quality_credit_delta_lower=self.rule.query(task, view, result['quality_prob'], reference))

    def commit(self, action, feedback):
        self.source.commit(action, feedback)
