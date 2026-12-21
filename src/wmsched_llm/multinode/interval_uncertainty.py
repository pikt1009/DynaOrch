"""Training-only interval innovations and nonanticipating FIFO chance branches."""
from __future__ import annotations

import math
from functools import lru_cache

import torch

from .planning import _reward, current_reward, advance_work, authorization_scenarios, beam_values


PROTOCOL = 'training_ratio_two_atom_mean_preserving_v1'


def fit_interval_laws(predictions, targets, valid):
    """Compress training residual ratios into two equal-count bin means per step.

    Only distribution shape is transferred. Weighted factors are normalized to
    one so uncertainty does not secretly change each model's forecast mean.
    This is an empirical approximation, not a calibrated prediction interval.
    """
    if (predictions.shape != targets.shape or predictions.ndim != 3 or predictions.shape[-1] != 10
            or valid.shape != targets.shape[:2] or valid.dtype != torch.bool):
        raise ValueError('Invalid interval fitting shapes')
    result = []
    for t in range(predictions.shape[1]):
        mask = valid[:, t]
        p, y = predictions[:, t, 0][mask], targets[:, t, 0][mask]
        if not len(y):
            # No uncertainty is estimated; callers report this horizon's zero support.
            result.append([dict(probability=1., factor=1.)])
            continue
        if (not torch.isfinite(p).all() or not torch.isfinite(y).all()
                or (p < 0).any() or (y < 0).any()):
            raise ValueError('Finite nonnegative training intervals required')
        ratio = y.double().expm1()/p.double().expm1().clamp_min(.1)
        if not torch.isfinite(ratio).all():
            raise ValueError('Nonfinite training interval ratios')
        if len(ratio) < 2 or ratio.max()-ratio.min() < 1e-10:
            result.append([dict(probability=1., factor=1.)])
            continue
        ordered = ratio.sort().values
        groups = (ordered[:len(ordered)//2], ordered[len(ordered)//2:])
        average = float(ratio.mean())
        result.append([dict(probability=len(g)/len(ratio), factor=float(g.mean())/average) for g in groups])
    return result


def _validate_laws(laws, steps):
    if len(laws) != steps:
        raise ValueError('Interval distribution horizon mismatch')
    for law in laws:
        if (not law or len(law) > 2
                or any(not math.isfinite(a['probability']) or a['probability'] <= 0
                       or not math.isfinite(a['factor']) or a['factor'] < 0 for a in law)
                or not math.isclose(sum(a['probability'] for a in law), 1., abs_tol=1e-7)
                or not math.isclose(sum(a['probability']*a['factor'] for a in law), 1., abs_tol=1e-7)):
            raise ValueError('Invalid mean-preserving interval distribution')


def interval_values(forecast, mask, work, node_indices, service_s, deadline_s, future,
                    authorization_prior, interval_laws, *, elapsed_s, decision_cost_s=0., current_rtt_s=None):
    """E_interval E_permission max_action(R + V); later chance stays hidden.

    Horizon-wise innovations are independent by explicit approximation. Task,
    service and quality forecasts remain the caller's fixed point estimates.
    """
    if len(future) > 3:
        raise ValueError('Interval chance tree supports at most three future events')
    _validate_laws(interval_laws, len(future))
    # Reuse the existing complete forecast/action/FIFO validation contract.
    base = beam_values(forecast, mask, work, node_indices, service_s, deadline_s, future,
                       elapsed_s=elapsed_s, decision_cost_s=decision_cost_s, current_rtt_s=current_rtt_s)
    authorization_scenarios(authorization_prior, 0)
    if any(len(p['allowed']) != len(node_indices) for p in authorization_prior):
        raise ValueError('Authorization prior action order mismatch')
    current_rtt_s = [0.]*len(node_indices) if current_rtt_s is None else current_rtt_s

    @lru_cache(maxsize=None)
    def continuation(step, queue, clock, arrival):
        if step == len(future):
            return 0.
        event = future[step]
        expected = 0.
        for atom in interval_laws[step]:
            next_arrival = arrival+event['interval_s']*atom['factor']
            if not math.isfinite(next_arrival):
                raise ValueError('Nonfinite imagined interval')
            now = max(clock, next_arrival)+decision_cost_s
            waiting = advance_work(queue, now-clock, -1, 0.)
            for pattern in authorization_prior:
                available = event.get('available', [True]*len(node_indices))
                allowed = [flag and ready for flag, ready in zip(pattern['allowed'], available)]
                for i, node in enumerate(node_indices):
                    if node < 0:
                        allowed[i] = not any(flag for flag, n in zip(allowed, node_indices) if n >= 0)
                choices = []
                for action, legal in enumerate(allowed):
                    if not legal:
                        continue
                    node = node_indices[action]
                    latency = now-next_arrival+(0. if node < 0 else
                        max(waiting[node], event['rtt_s'][action]/2.)+event['service_s'][action]+event['rtt_s'][action]/2.)
                    after = advance_work(waiting, 0., node, event['service_s'][action], event['rtt_s'][action])
                    choices.append(_reward(event['quality'][action], latency, event['deadline_s'])
                        +continuation(step+1, tuple(after), now, next_arrival))
                if not choices:
                    choices.append(_reward(0., now-next_arrival, event['deadline_s'])
                        +continuation(step+1, tuple(waiting), now, next_arrival))
                expected += atom['probability']*pattern['probability']*max(choices)
        return expected

    for first in mask.nonzero().flatten().tolist():
        after = advance_work(work, 0., node_indices[first], service_s[first], current_rtt_s[first])
        current = current_reward(forecast, first, deadline_s)
        base[first] = current+continuation(0, tuple(after), elapsed_s, 0.)
    return base
