"""Pure estimated FIFO branches; no factual future request or outcome access."""
from __future__ import annotations

import math
import itertools
from collections import Counter
from functools import lru_cache

import torch

from ..routing.service_time import estimate_service_s
from .session import MultiNodeSession


def _reward(quality, latency, deadline):
    return quality*float(latency <= deadline)+.5*quality-.1*min(latency/deadline, 4.)


def _validate_deadline_probability(forecast):
    probability = forecast.get('deadline_probability')
    if probability is not None and (probability.shape != forecast['quality_prob'].shape
            or not torch.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any()):
        raise ValueError('Invalid deadline probability in current forecast')


def current_reward(forecast, action, deadline):
    quality, latency = float(forecast['quality_prob'][action]), float(forecast['latency_s'][action])
    if 'deadline_probability' not in forecast:
        return _reward(quality, latency, deadline)
    return quality*float(forecast['deadline_probability'][action])+.5*quality-.1*min(latency/deadline, 4.)


def quality_safe_mask(forecast, allowed, deadline):
    """Point-prediction protection relative to H1, not a factual quality guarantee."""
    quality, latency = forecast['quality_prob'], forecast['latency_s']
    _validate_deadline_probability(forecast)
    joint = quality*(latency <= deadline) if 'deadline_probability' not in forecast else quality*forecast['deadline_probability']
    value = joint+.5*quality-.1*(latency/deadline).clamp(0., 4.)
    baseline = int(value.masked_fill(~allowed, -torch.inf).argmax())
    return allowed & (quality >= quality[baseline]-1e-8) & (joint >= joint[baseline]-1e-8)


def advance_work(work, dt, node, service, rtt_s=0.):
    if (not work or any(not math.isfinite(v) or v < 0 for v in [*work, dt, service, rtt_s])
            or node not in range(-1, len(work))):
        raise ValueError('Invalid finite queue transition')
    result = [max(v-dt, 0.) for v in work]
    if node >= 0:
        result[node] = max(result[node], rtt_s/2.)+service
    return result


def beam_values(forecast, mask, work, node_indices, service_s, deadline_s, future,
                *, elapsed_s, beam_width=4, decision_cost_s=0., current_rtt_s=None):
    count = len(node_indices)
    _validate_deadline_probability(forecast)
    current_rtt_s = [0.]*count if current_rtt_s is None else current_rtt_s
    if (count == 0 or len(service_s) != count or mask.shape != (count,) or mask.dtype != torch.bool
            or not mask.any() or beam_width < 1 or not math.isfinite(deadline_s) or deadline_s <= 0
            or len(current_rtt_s) != count
            or any(not math.isfinite(v) or v < 0 for v in [elapsed_s, decision_cost_s, *service_s, *work, *current_rtt_s])
            or any(n not in range(-1, len(work)) for n in node_indices)
            or any(forecast[k].shape != (count,) or not torch.isfinite(forecast[k]).all()
                   for k in ('latency_s', 'quality_prob'))
            or (forecast['latency_s'] < 0).any()
            or ((forecast['quality_prob'] < 0) | (forecast['quality_prob'] > 1)).any()):
        raise ValueError('Invalid finite planning forecast/queue/action contract')
    for event in future:
        vals = [event['interval_s'], event['deadline_s'], *event['service_s'], *event['rtt_s'], *event['quality']]
        if (any(not math.isfinite(v) or v < 0 for v in vals) or event['deadline_s'] <= 0
                or any(len(event[k]) != count for k in ('service_s', 'rtt_s', 'quality', 'allowed'))
                or any(q > 1 for q in event['quality'])):
            raise ValueError('Invalid finite predicted future descriptor')
    scores = torch.full((count,), -torch.inf)
    for first in mask.nonzero().flatten().tolist():
        initial = current_reward(forecast, first, deadline_s)
        queue = advance_work(work, 0., node_indices[first], service_s[first], current_rtt_s[first])
        beams = [(initial, queue, elapsed_s)]
        arrival = 0.
        for event in future:
            arrival += event['interval_s']
            expanded = []
            legal = [i for i, flag in enumerate(event['allowed']) if flag]
            for value, queue, clock in beams:
                routing_at = max(clock, arrival)+decision_cost_s
                waiting = advance_work(queue, routing_at-clock, -1, 0.)
                for a in legal:
                    node = node_indices[a]
                    latency = routing_at-arrival+(0. if node < 0 else
                        max(waiting[node], event['rtt_s'][a]/2.)+event['service_s'][a]+event['rtt_s'][a]/2.)
                    reward = _reward(event['quality'][a], latency, event['deadline_s'])
                    after = advance_work(waiting, 0., node, event['service_s'][a], event['rtt_s'][a])
                    expanded.append((value+reward, after, routing_at))
                if not legal:
                    expanded.append((value+_reward(0., routing_at-arrival, event['deadline_s']), waiting, routing_at))
            beams = sorted(expanded, key=lambda item: item[0], reverse=True)[:beam_width]
        scores[first] = beams[0][0]
    return scores


def nonanticipating_values(forecast, mask, work, node_indices, service_s, deadline_s, future,
                          authorization_prior, *, elapsed_s, decision_cost_s=0., current_rtt_s=None):
    """Chance is revealed at each arrival, before that action but not earlier ones."""
    if len(future) > 3:
        raise ValueError('Exact authorization-tree planning supports at most three future events')
    base = beam_values(forecast, mask, work, node_indices, service_s, deadline_s, future,
        elapsed_s=elapsed_s, decision_cost_s=decision_cost_s, current_rtt_s=current_rtt_s)
    authorization_scenarios(authorization_prior, 0)  # Validate the distribution once.
    if any(len(p['allowed']) != len(node_indices) for p in authorization_prior):
        raise ValueError('Authorization prior action order mismatch')
    current_rtt_s = [0.]*len(node_indices) if current_rtt_s is None else current_rtt_s
    arrivals, clocks, previous = [], [], elapsed_s
    arrival = 0.
    for event in future:
        arrival += event['interval_s']
        now = max(previous, arrival)+decision_cost_s
        arrivals.append(arrival)
        clocks.append((now, now-previous))
        previous = now

    @lru_cache(maxsize=None)
    def continuation(step, queue):
        if step == len(future):
            return 0.
        event = future[step]
        now, delta = clocks[step]
        waiting = advance_work(queue, delta, -1, 0.)
        expected = 0.
        for pattern in authorization_prior:
            available = event.get('available', [True]*len(node_indices))
            allowed = [flag and ready for flag, ready in zip(pattern['allowed'], available)]
            rejects = [i for i, n in enumerate(node_indices) if n < 0]
            for i in rejects:
                allowed[i] = not any(flag for flag, n in zip(allowed, node_indices) if n >= 0)
            choices = []
            for a, legal in enumerate(allowed):
                if not legal:
                    continue
                node = node_indices[a]
                latency = now-arrivals[step]+(0. if node < 0 else
                    max(waiting[node], event['rtt_s'][a]/2.)+event['service_s'][a]+event['rtt_s'][a]/2.)
                after = advance_work(waiting, 0., node, event['service_s'][a], event['rtt_s'][a])
                choices.append(_reward(event['quality'][a], latency, event['deadline_s'])
                               +continuation(step+1, tuple(after)))
            if not choices:
                choices.append(_reward(0., now-arrivals[step], event['deadline_s'])
                               +continuation(step+1, tuple(waiting)))
            expected += pattern['probability']*max(choices)
        return expected

    for first in mask.nonzero().flatten().tolist():
        after = advance_work(work, 0., node_indices[first], service_s[first], current_rtt_s[first])
        current = current_reward(forecast, first, deadline_s)
        base[first] = current+continuation(0, tuple(after))
    return base


def fit_authorization_prior(data):
    """Training request frequency, never future caller permissions at inference."""
    counts = Counter()
    for episode in data['episodes']['train']:
        session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        for permitted in session.env.episode['allowed_nodes']:
            flags = [a['kind'] != 'reject' and a['node_id'] in permitted
                     and session.nodes[a['node_index']].get('healthy', True) for a in session.actions]
            flags[-1] = not any(flags)
            counts[tuple(flags)] += 1
    total = sum(counts.values())
    if not total:
        raise ValueError('No training authorization observations')
    return [dict(allowed=list(flags), probability=count/total) for flags, count in sorted(counts.items())]


def authorization_scenarios(prior, steps):
    if (not prior or steps < 0 or any(not math.isfinite(p['probability']) or p['probability'] <= 0
                                    or not p['allowed'] or not any(p['allowed'])
                                    or any(type(f) is not bool for f in p['allowed']) for p in prior)
            or len({len(p['allowed']) for p in prior}) != 1
            or not math.isclose(sum(p['probability'] for p in prior), 1., abs_tol=1e-6)):
        raise ValueError('Invalid training authorization distribution')
    if len(prior)**steps <= 64:
        return [(math.prod(p['probability'] for p in combination), [p['allowed'] for p in combination])
                for combination in itertools.product(prior, repeat=steps)]
    # Bounded common random numbers for larger, explicitly configured topologies/horizons.
    generator = torch.Generator().manual_seed(2026)
    ids = torch.multinomial(torch.tensor([p['probability'] for p in prior]), 64*steps,
                            replacement=True, generator=generator).reshape(64, steps)
    return [(1/64, [prior[i]['allowed'] for i in row.tolist()]) for row in ids]


def predicted_events(descriptors, data):
    if (descriptors.ndim != 2 or descriptors.shape[-1] != 10 or not torch.isfinite(descriptors).all()
            or (descriptors < 0).any() or (descriptors[:, 1] > 1).any()
            or not torch.allclose(descriptors[:, 5:].sum(-1), torch.ones(len(descriptors)), atol=1e-5)):
        raise ValueError('Invalid predicted request descriptors')
    actions, nodes, catalog = data['actions'], data['nodes'], data['catalog']
    trusted = set(data['config']['trusted_node_ids'])
    events = []
    for descriptor in descriptors:
        weights = [1-float(descriptor[1]), float(descriptor[1])]
        services, qualities = torch.zeros(len(catalog['registry'])), torch.zeros(len(actions))
        for code, task in enumerate(('gsm8k', 'mbpp')):
            if weights[code] == 0:
                continue
            if task not in data['quality_baseline']:
                raise ValueError('Predicted task has no training quality prior')
            state = torch.zeros(17)
            state[6], state[7:9], state[12:17] = float(code), descriptor[2:4], descriptor[5:]
            services += weights[code]*estimate_service_s(state, catalog)
            qualities += weights[code]*torch.tensor(data['quality_baseline'][task])
        allowed, service, rtt = [], [], []
        for action in actions:
            reject = action['kind'] == 'reject'
            node = None if reject else nodes[action['node_index']]
            allowed.append(not reject and node['id'] in trusted and node.get('healthy', True))
            service.append(0. if reject else float(services[action['registry_index']])*node['service_multiplier'])
            rtt.append(0. if reject else float(node['network_rtt_s']))
        # Unknown future authorization uses only known trusted nodes, not future caller metadata.
        allowed[-1] = not any(allowed)
        available = [a['kind'] == 'reject' or nodes[a['node_index']].get('healthy', True) for a in actions]
        events.append(dict(interval_s=math.expm1(float(descriptor[0])),
            deadline_s=max(math.expm1(float(descriptor[4])), 1e-4),
            service_s=service, quality=qualities.tolist(), allowed=allowed, available=available, rtt_s=rtt))
    return events


def plan_dispatch(session, data, current_forecast, future_descriptors, *, beam_width=4, authorization_prior=None,
                  quality_guard=False, interval_laws=None):
    actions, nodes, env = session.actions, session.nodes, session.env
    state = session.state()
    services = estimate_service_s(state[:17], data['catalog'])
    node_indices = [-1 if a['kind'] == 'reject' else a['node_index'] for a in actions]
    current_service = [0. if a['kind'] == 'reject' else float(services[a['registry_index']])
                       * nodes[a['node_index']]['service_multiplier'] for a in actions]
    current_rtt = [0. if a['kind'] == 'reject' else float(nodes[a['node_index']]['network_rtt_s']) for a in actions]
    work = [float(env.node_state(n)[1]) for n in range(len(nodes))]
    events = predicted_events(future_descriptors, data)
    kwargs = dict(elapsed_s=float(state[len(nodes)*17]),
                  decision_cost_s=float(session.config['decision_cost_s']), current_rtt_s=current_rtt)
    if interval_laws is not None:
        if authorization_prior is None:
            raise ValueError('Interval uncertainty requires an explicit authorization prior')
        from .interval_uncertainty import interval_values
        values = interval_values(current_forecast, session.mask(), work, node_indices, current_service,
            float(state[9]), events, authorization_prior, interval_laws, **kwargs)
    elif authorization_prior is None:
        values = beam_values(current_forecast, session.mask(), work, node_indices, current_service,
            float(state[9]), events, beam_width=beam_width, **kwargs)
    else:
        values = nonanticipating_values(current_forecast, session.mask(), work, node_indices, current_service,
            float(state[9]), events, authorization_prior, **kwargs)
    unrestricted = int(values.argmax())
    if quality_guard:
        values = values.masked_fill(~quality_safe_mask(current_forecast, session.mask(), state[9]), -torch.inf)
    return dict(action=int(values.argmax()), values=values, unrestricted_action=unrestricted)
