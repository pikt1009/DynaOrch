"""Causal request descriptors; future arrays are supervision, never online input."""
from __future__ import annotations

import torch


DESCRIPTOR_NAMES = ['log1p_interarrival_s', 'mbpp_probability', 'input_length_feature',
                    'output_length_prior_feature', 'log1p_deadline_s'] + [f'difficulty_{i}' for i in range(5)]


def request_descriptor(context, interval):
    context = torch.as_tensor(context).detach().float().cpu()
    interval = float(interval)
    if (context.shape != (17,) or not torch.isfinite(context).all()
            or not 0 <= interval < float('inf') or context[6] not in (0., 1.)
            or (context[7:9] < 0).any() or context[9] <= 0
            or (context[12:17] < 0).any()
            or not torch.isclose(context[12:17].sum(), torch.tensor(1.), atol=1e-5)):
        raise ValueError('Invalid observed request descriptor or arrival interval')
    return torch.cat((torch.log1p(torch.tensor([interval])), context[6:9],
                      torch.log1p(context[9:10]), context[12:17]))


def observed_request(session):
    """Only the original first-stage descriptor at the current arrival is read."""
    t, ep = session.env.cursor, session.env.episode
    if session.env.done:
        raise ValueError('No current request after episode end')
    interval = 0. if t == 0 else float(ep['arrivals'][t]-ep['arrivals'][t-1])
    return request_descriptor(ep['context'][t], interval)


def episode_observations(episode):
    context = episode['context']
    arrivals = torch.as_tensor(episode['arrivals']).float()
    if (context.ndim != 2 or context.shape[1] != 17 or len(context) == 0
            or arrivals.ndim != 1 or len(arrivals) not in (len(context), len(context)+1)
            or not torch.isfinite(arrivals).all()
            or (arrivals < 0).any() or (arrivals[1:] < arrivals[:-1]).any()):
        raise ValueError('Invalid episode arrivals/context')
    return torch.stack([request_descriptor(row, 0. if t == 0 else arrivals[t]-arrivals[t-1])
                        for t, row in enumerate(context)])


def history_window(prefix, history):
    if history < 1 or prefix.ndim != 2 or prefix.shape[1] != 10 or not len(prefix):
        raise ValueError('Invalid observed history')
    result, mask = prefix.new_zeros(history, 10), torch.zeros(history, dtype=torch.bool)
    count = min(len(prefix), history)
    result[-count:], mask[-count:] = prefix[-count:], True
    return result, mask


def forecast_windows(episodes, *, history=8, horizon=3):
    if history < 1 or horizon < 1 or not episodes:
        raise ValueError('Nonempty episodes and positive history/horizon required')
    rows = {k: [] for k in ('history', 'history_mask', 'targets', 'target_mask')}
    for ep in episodes:
        observed = episode_observations(ep)
        for t in range(len(observed)):
            past, mask = history_window(observed[:t+1], history)
            target, valid = observed.new_zeros(horizon, 10), torch.zeros(horizon, dtype=torch.bool)
            count = min(horizon, len(observed)-t-1)
            target[:count], valid[:count] = observed[t+1:t+1+count], True
            for key, value in zip(rows, (past, mask, target, valid)):
                rows[key].append(value)
    return {key: torch.stack(value) for key, value in rows.items()}


def fit_scaling(training, *, physical=False):
    values = training['history'][training['history_mask']]
    if not len(values) or not torch.isfinite(values).all():
        raise ValueError('Finite training histories required for scaling')
    result = dict(mean=values.mean(0), std=values.std(0, unbiased=False).clamp_min(.1),
                  minimum=values.min(0).values, maximum=values.max(0).values)
    if physical:
        # Each future event once, rather than repeatedly weighting overlapping histories.
        intervals = training['targets'][:, 0, 0][training['target_mask'][:, 0]].expm1()
        if not len(intervals) or not torch.isfinite(intervals).all():
            raise ValueError('Finite training intervals required')
        result['interval_std_s'] = intervals.std(unbiased=False).clamp_min(.1)
    return result
