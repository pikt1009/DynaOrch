"""Causal, costed use of a relative-quality score after a successful probe."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .session import MultiNodeSession


class PostProbeRisk:
    def __init__(self, bank, head, variant):
        self.bank, self.head, self.variant = bank, head, variant
        self.index = {key:i for i,key in enumerate(bank['keys'])}

    def score(self, session):
        cursor = session.env.cursor
        if cursor not in session.env.probed:
            raise RuntimeError('Relative quality features require a successful probe')
        ep = session.env.episode
        key = (ep['datasets'][cursor],ep['request_ids'][cursor])
        if key not in self.index:
            raise ValueError('Current request has no bound observable probe features')
        values = self.bank[self.variant][[self.index[key]]]
        probabilities = self.head.probabilities(values)[0]
        if probabilities.shape != (3,) or not np.isfinite(probabilities).all():
            raise ValueError('Invalid post-probe relative-quality probabilities')
        return float(probabilities[2]-probabilities[0])


def _latencies(forecast, allowed):
    latency = torch.as_tensor(forecast['latency_s']).detach().cpu()
    if (latency.shape != allowed.shape or not torch.isfinite(latency).all()
            or (latency < 0).any()):
        raise ValueError('Finite causal candidate latency forecasts required')
    return latency


def risk_rollout(data, episodes, predictor_bundle, scorer, cutoffs, *, candidate=2, controller=None,
        session_factory=None, dispatch_controller=None):
    """The trigger sees no post-probe features or candidate answer labels."""
    if not 0 <= candidate < len(data['actions'])-1:
        raise ValueError('Risk-gated candidate must be a dispatch action')
    rows = []
    config = dict(data['config'],probe_tasks=['gsm8k','mbpp'])
    for episode_id, original in enumerate(episodes):
        episode = dict(original,probe_eligible=torch.ones(len(original['context']),dtype=torch.bool))
        factory = MultiNodeSession if session_factory is None else session_factory
        session = factory(episode,data['catalog'],data['nodes'],config)
        predictor = predictor_bundle.fork()
        while not session.env.done:
            started = time.perf_counter()
            cursor = session.env.cursor
            task, request = episode['datasets'][cursor],episode['request_ids'][cursor]
            # This charges the existing decision proxy exactly once.
            gate = session.begin_decision(enable_probe=False)
            allowed = session.mask()
            prior = torch.tensor(data['quality_baseline'][task])
            reference = int(prior.masked_fill(~allowed,-torch.inf).argmax())
            forecast = predictor.predict(session)
            latency = _latencies(forecast,allowed)
            cutoff = cutoffs.get(task)
            node = session.env._probe_node()
            trigger = False
            if cutoff is not None and allowed[candidate] and reference != candidate and node is not None:
                queued = float(session.env.node_state(node)[1])
                bound = float(session.env.catalog['probe_budget_s'])+queued+session.nodes[node]['network_rtt_s']
                deadline = float(episode['context'][cursor,9])
                trigger = (float(latency[candidate])+bound < float(latency[reference])
                    and float(latency[candidate])+bound <= deadline)
            if trigger and controller is not None:
                trigger = controller.choose(session,forecast,phase=0,score=0.,cutoff=cutoff,
                    episode=episode_id,step=cursor)
            if trigger:
                status = session.env.probe_status()
                before = cursor in session.env.probe_results
                session.env.maybe_probe()
                info = session.env.probe_results.get(cursor,{})
                gate = dict(probe_status=info.get('status',status),
                    probe_attempted=cursor in session.env.probe_results and not before)
                forecast = predictor.predict(session)
                allowed = session.mask()
                latency = _latencies(forecast,allowed)
                reference = int(prior.masked_fill(~allowed,-torch.inf).argmax())
            action, score = reference, None
            if cursor in session.env.probed:
                score = scorer.score(session)
                if not math.isfinite(score):
                    raise ValueError('Post-probe risk score must be finite')
                if (cutoff is not None and score >= cutoff and allowed[candidate]
                        and float(latency[candidate]) < float(latency[reference])):
                    choose = (controller is None or controller.choose(session,forecast,
                        phase=1,score=score,cutoff=cutoff,episode=episode_id,step=cursor))
                    if choose:
                        action = candidate
            if dispatch_controller is not None:
                action = dispatch_controller.choose(session, forecast, proposed_action=action,
                    episode=episode_id, step=cursor)
                if type(action) is not int or not 0 <= action < len(allowed) or not allowed[action]:
                    raise ValueError('Dispatch controller returned an unauthorized action')
            compute_ms = (time.perf_counter()-started)*1000.
            if session_factory is not None and hasattr(session, 'audit_dispatch'):
                action = session.audit_dispatch(action)
            row = session.step(action)
            predictor.commit(action,session.feedback())
            row.update(gate,episode=episode_id,task=task,request=request,
                reference_action=reference,risk_cutoff=cutoff,quality_risk_score=score,
                probe_triggered=bool(trigger),switched_from_reference=action != reference,
                decision_compute_ms=compute_ms,forecast_latency_s=float(latency[action]))
            rows.append(row)
        if hasattr(session.env,'drain'):
            session.env.drain()
    return rows
