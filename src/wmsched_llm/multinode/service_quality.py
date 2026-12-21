"""Strict, training-defined per-task answer quality constraints for GRPO."""
from __future__ import annotations

from collections import Counter
import copy
import math

import torch

from .session import MultiNodeSession, digest


PROTOCOL = 'per_task_quality_lagrangian_v1'


def _measure_quality_first_reference(data, phase):
    counts, correct = Counter(), Counter()
    for ep in data['episodes'][phase]:
        session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        while not session.env.done:
            task = ep['datasets'][session.env.cursor]
            prior = torch.tensor(data['quality_baseline'][task])
            action = int(prior.masked_fill(~session.mask(), -torch.inf).argmax())
            quality = session.step(action)['quality']
            counts[task] += 1
            correct[task] += quality
    if not counts:
        raise ValueError('Quality reference requires training requests')
    total = sum(counts.values())
    return dict(protocol='training_quality_first_reference_v1',
        targets={task: correct[task]/n for task, n in sorted(counts.items())},
        frequencies={task: n/total for task, n in sorted(counts.items())}, counts=dict(sorted(counts.items())))


def fit_quality_reference(data):
    return _measure_quality_first_reference(data, 'train')


def same_stream_quality_reference(data, phase='validation'):
    """Measure a TRAIN-selected frozen policy; do not fit to this stream's labels."""
    reference = _measure_quality_first_reference(data, phase)
    reference.update(protocol='train_selected_quality_first_same_stream_v1', selection_split='train',
        measurement_split=phase, policy_sha256=digest(dict(priors=data['quality_baseline'],
            actions=data['actions'], contract=data['contract_hash'])))
    return reference


def paired_training_reference(data, episode):
    """TRAIN feedback only: frozen prior policy, with its own causal queue."""
    if not any(episode is ep for ep in data['episodes']['train']):
        raise ValueError('Paired quality feedback requires a TRAIN episode')
    session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
    rows = []
    while not session.env.done:
        t = session.env.cursor
        task = episode['datasets'][t]
        prior = torch.tensor(data['quality_baseline'][task])
        action = int(prior.masked_fill(~session.mask(), -torch.inf).argmax())
        quality = session.step(action)['quality']
        rows.append(dict(dataset=task, request_id=episode['request_ids'][t], step=t,
                         reference_action=action, reference_quality=quality))
    return rows


class QualityConstraint:
    def __init__(self, reference, *, initial=1., learning_rate=1., maximum=100.,
                 training_reference='training_absolute'):
        targets, frequencies = reference['targets'], reference['frequencies']
        if (not targets or set(targets) != set(frequencies)
                or any(not math.isfinite(v) or not 0 <= v <= 1 for v in targets.values())
                or any(not math.isfinite(v) or v <= 0 for v in frequencies.values())
                or not math.isclose(sum(frequencies.values()), 1., abs_tol=1e-8)
                or any(not math.isfinite(v) for v in (initial, learning_rate, maximum))
                or not 0 <= initial <= maximum or learning_rate <= 0 or maximum <= 0
                or training_reference not in ('training_absolute', 'same_stream')):
            raise ValueError('Invalid strict service quality constraint')
        self.reference = copy.deepcopy(reference)
        self.multipliers = {task: float(initial) for task in targets}
        self.learning_rate, self.maximum = float(learning_rate), float(maximum)
        self.training_reference = training_reference

    def _groups(self, rows):
        groups = {task: [] for task in self.reference['targets']}
        for row in rows:
            if row['dataset'] not in groups or row['quality'] not in (0., 1.):
                raise ValueError('Quality constraint requires known tasks and strict binary scores')
            groups[row['dataset']].append(float(row['quality']))
        return groups

    def evaluate(self, rows):
        tasks = {}
        for task, values in self._groups(rows).items():
            target = self.reference['targets'][task]
            quality = sum(values)/len(values) if values else None
            tasks[task] = dict(samples=len(values), quality=quality, target=target,
                shortfall=max(target-quality, 0.) if values else 1.,
                satisfied=bool(values) and quality+1e-12 >= target)
        return dict(protocol=PROTOCOL, per_task=tasks,
                    satisfied=all(item['satisfied'] for item in tasks.values()))

    def rank(self, rows, mean_reward):
        report = self.evaluate(rows)
        gaps = [item['shortfall'] for item in report['per_task'].values()]
        return (report['satisfied'], -max(gaps), -sum(gaps), mean_reward)

    def adjustment(self, rows):
        self._groups(rows)
        if not rows:
            raise ValueError('Quality adjustment requires executed requests')
        return sum(self.multipliers[r['dataset']]
                   *(r['quality']-self._training_target(r))
                   /self.reference['frequencies'][r['dataset']] for r in rows)/len(rows)

    def _training_target(self, row):
        if self.training_reference == 'training_absolute':
            return self.reference['targets'][row['dataset']]
        value = row.get('reference_quality')
        if value not in (0., 1.):
            raise ValueError('Paired TRAIN feedback requires strict binary reference_quality')
        return float(value)

    def update(self, training_rows):
        groups = self._groups(training_rows)
        targets = {task: [] for task in groups}
        for row in training_rows:
            targets[row['dataset']].append(self._training_target(row))
        for task, values in groups.items():
            if values:
                gap = ((sum(targets[task])-sum(values))/len(values)
                       if self.training_reference == 'same_stream' else
                       self.reference['targets'][task]-sum(values)/len(values))
                self.multipliers[task] = min(self.maximum, max(0., self.multipliers[task]+self.learning_rate*gap))

    def state(self):
        state = dict(protocol=PROTOCOL, reference=copy.deepcopy(self.reference),
                    multipliers=dict(self.multipliers), learning_rate=self.learning_rate, maximum=self.maximum)
        if self.training_reference != 'training_absolute':
            state['training_reference'] = self.training_reference
        return state

    @classmethod
    def from_state(cls, state):
        if state.get('protocol') != PROTOCOL:
            raise ValueError('Invalid quality constraint checkpoint')
        result = cls(state['reference'], initial=0., learning_rate=state['learning_rate'], maximum=state['maximum'],
                     training_reference=state.get('training_reference', 'training_absolute'))
        values = state['multipliers']
        if (set(values) != set(result.multipliers)
                or any(not math.isfinite(v) or not 0 <= v <= result.maximum for v in values.values())):
            raise ValueError('Invalid quality multipliers')
        result.multipliers = dict(values)
        return result
