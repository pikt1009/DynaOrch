"""Causal single-device routing and frozen H=1 candidate forecasts."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from .service_time import estimate_service_s


class RoutingEnvironment:
    """All candidates share one FIFO device; labels are execution feedback only."""

    def __init__(self, episode, catalog):
        self.episode, self.catalog = episode, catalog
        self.cursor, self.jobs, self.records = 0, [], []
        self.decision_free_s, self.previous_decision_s = 0., 0.
        self.probed, self.probe_count = set(), 0
        self.probe_attempts = {}
        n, actions = len(episode['context']), len(catalog['registry'])
        coverage = episode.get('outcome_coverage', torch.ones(actions, dtype=torch.bool))
        if (not isinstance(coverage, torch.Tensor) or coverage.dtype != torch.bool
                or coverage.shape != (actions,) or not coverage.any()):
            raise ValueError('Invalid explicit outcome coverage')
        self.outcome_coverage = coverage.clone()
        if (episode['context'].shape != (n, 17) or episode['arrivals'].shape != (n + 1,)
                or episode['inference_s'].shape != (n, actions) or episode['quality'].shape != (n, actions)
                or n < 1 or not torch.isfinite(episode['context']).all()
                or not torch.isfinite(episode['arrivals']).all() or (episode['arrivals'].diff() < 0).any()
                or not torch.isfinite(episode['inference_s'][:, coverage]).all()
                or (episode['inference_s'][:, coverage] <= 0).any()
                or not torch.isfinite(episode['quality'][:, coverage]).all()
                or ((episode['quality'][:, coverage] < 0) | (episode['quality'][:, coverage] > 1)).any()):
            raise ValueError('Routing episodes require complete finite scored candidate outcomes')
        if (not torch.isnan(episode['inference_s'][:, ~coverage]).all()
                or not torch.isnan(episode['quality'][:, ~coverage]).all()):
            raise ValueError('Explicitly unmeasured outcome coverage slots must remain NaN')
        probabilities = episode['context'][:, 12:]
        if (probabilities < 0).any() or not torch.allclose(probabilities.sum(1), torch.ones(n), atol=1e-5):
            raise ValueError('Difficulty probabilities must be normalized')
        if (episode['context'][:, 9] <= 0).any():
            raise ValueError('Request deadlines must be positive')

    @property
    def done(self):
        return self.cursor == len(self.episode['context'])

    @property
    def now(self):
        if self.done:
            return max(self.decision_free_s, float(self.episode['arrivals'][-1]))
        return max(self.decision_free_s, float(self.episode['arrivals'][self.cursor]))

    def action_mask(self):
        mask = (self.catalog['memory_mb'] <= self.catalog['memory_budget_mb']) & self.outcome_coverage
        if not mask.any():
            raise ValueError('No candidate fits the profile memory budget')
        return mask

    def state(self):
        if self.done:
            raise RuntimeError('Episode has no pending request')
        return self._observable(self.now, self.cursor, self.episode['context'][self.cursor])

    def observation(self):
        if not self.done:
            return self.state()
        return self._observable(self.now, self.cursor, self.episode['context'][-1])

    def _observable(self, now, index, context):
        unfinished = [job for job in self.jobs if job['finish_s'] > now]
        running = next((job for job in unfinished if job['start_s'] <= now), None)
        completed = [job for job in self.jobs if job['finish_s'] <= now]
        work = sum(job['estimated_s'] for job in unfinished if job is not running)
        if running is not None:
            work += max(running['estimated_s'] - (now - running['start_s']), 0.)
        active = running if running is not None else (completed[-1] if completed else None)
        state = context.clone()
        state[0:4] = torch.tensor([len(unfinished), work, float(running is not None),
            0. if active is None else float(self.catalog['memory_mb'][active['action']]) / self.catalog['memory_budget_mb']])
        state[4] = 0. if index == 0 else now - self.previous_decision_s
        arrivals = self.episode['arrivals'][:index + 1]
        state[5] = float(((arrivals >= now - 10) & (arrivals <= now)).sum()) / 10.
        state[10] = 0. if not completed else completed[-1]['latency_s']
        state[11] = -1. if not self.jobs else self.jobs[-1]['action'] / max(len(self.catalog['registry']) - 1, 1)
        if index in self.probed:
            state[12:] = self.episode['stage2_probabilities'][index]
        return state

    def service_times(self):
        return estimate_service_s(self.episode['context'][self.cursor], self.catalog)

    def switch_costs(self):
        if not self.jobs:
            return self.catalog['load_s'].clone()
        costs = self.catalog['switch_s'].clone()
        costs[self.jobs[-1]['action']] = 0
        return costs

    def probe_status(self):
        if self.done or self.cursor in self.probe_attempts:
            return 'already_probed_or_done'
        index = self.catalog['probe_index']
        quota = int(len(self.episode['context']) * self.catalog['max_probe_fraction'])
        if not bool(self.episode['probe_eligible'][self.cursor]):
            return 'confidence_or_task_guard'
        if index is None or not self.action_mask()[index]:
            return 'probe_unavailable'
        if self.probe_count >= quota:
            return 'quota'
        # Never load a probe model. Only an idle, already resident matching model qualifies.
        if any(job['finish_s'] > self.now for job in self.jobs):
            return 'device_busy'
        if not self.jobs or self.jobs[-1]['action'] != index:
            return 'not_resident'
        elapsed = self.now - float(self.episode['arrivals'][self.cursor])
        deadline = float(self.episode['context'][self.cursor, 9])
        allowed_service = (self.service_times() + self.switch_costs())[self.action_mask()]
        if elapsed + self.catalog['probe_budget_s'] + float(allowed_service.min()) > deadline:
            return 'deadline_budget'
        return 'eligible'

    def maybe_probe(self):
        if self.probe_status() != 'eligible':
            return False
        measured = float(self.episode['probe_latency_s'][self.cursor])
        if not math.isfinite(measured) or measured < 0:
            raise ValueError('Probe latency must be finite and nonnegative')
        # The reserve is a hard prefix-execution cap, not merely admission advice.
        charged = min(measured, float(self.catalog['probe_budget_s']))
        self.decision_free_s = self.now + charged
        success = measured <= self.catalog['probe_budget_s']
        self.probe_attempts[self.cursor] = dict(status='used' if success else 'timeout', charged_s=charged)
        if success:
            self.probed.add(self.cursor)
        self.probe_count += 1
        return success

    def step(self, action, *, teacher_only_allow_memory_violation=False):
        if (self.done or not 0 <= action < len(self.catalog['registry'])
                or not self.outcome_coverage[action]
                or (not teacher_only_allow_memory_violation and not self.action_mask()[action])):
            raise ValueError('Unavailable routing action')
        now, t = self.now, self.cursor
        arrival = float(self.episode['arrivals'][t])
        start = max(now, self.jobs[-1]['finish_s'] if self.jobs else now)
        switch = float(self.switch_costs()[action])
        inference = float(self.episode['inference_s'][t, action])
        finish = start + switch + inference
        quality = float(self.episode['quality'][t, action] >= 1 - 1e-9)
        probe = self.probe_attempts.get(t, {}).get('charged_s', 0.)
        latency, deadline = finish - arrival, float(self.episode['context'][t, 9])
        record = dict(step=t, request_id=self.episode['request_ids'][t], dataset=self.episode['datasets'][t],
            action=action, instance_key=self.catalog['registry'][action], arrival_s=arrival, routing_at_s=now,
            start_s=start, finish_s=finish, switch_s=switch, inference_s=inference,
            probe_s=probe, used_probe=t in self.probed, queue_s=start-arrival-probe,
            latency_s=latency, deadline_s=deadline, quality=quality,
            joint_satisfied=float(quality == 1 and latency <= deadline
                                  and self.catalog['memory_mb'][action] <= self.catalog['memory_budget_mb']),
            switched=bool(self.jobs and self.jobs[-1]['action'] != action),
            estimated_s=float(self.service_times()[action]) + switch)
        self.jobs.append(record)
        self.records.append(record)
        self.previous_decision_s, self.cursor = now, t + 1
        return record

    def counterfactual(self, action):
        """Offline scored fork, not a free alternative execution in live deployment."""
        branch = copy.copy(self)
        branch.jobs, branch.records = self.jobs.copy(), self.records.copy()
        return branch.step(action)

    def drain(self):
        if not self.done:
            raise RuntimeError('Finish the scheduled episode before collecting training feedback')
        self.decision_free_s = max(self.decision_free_s, self.jobs[-1]['finish_s'])
        return self.records


class ForecastAdapter:
    """Keep recurrent history and decode the checkpoint's log-latency correctly."""

    def __init__(self, model, normalizer, *, particles=4, seed=2026):
        if particles < 1:
            raise ValueError('Particle count must be positive')
        self.model, self.normalizer, self.particles, self.seed = model, normalizer, particles, seed
        self.model.eval().requires_grad_(False)
        device = next(model.parameters()).device
        self.h = torch.zeros(1, model.hidden_dim, device=device)
        self.z = torch.zeros(1, model.latent_dim, device=device)
        self.pending, self.events = None, 0

    def observe(self, state):
        if self.pending is not None:
            previous, action = self.pending
            with torch.no_grad():
                out = self.model(self.h, self.z, action, self.normalizer.transform(previous),
                    self.normalizer.transform(state.reshape(1, -1).to(self.h.device)),
                    generator=torch.Generator(device=self.h.device).manual_seed(self.seed + self.events))
            self.h, self.z, self.pending = out['h'], out['z'], None

    def predict(self, state, *, remaining_deadline_s=None):
        n, p = self.model.action_dim, self.particles
        device = self.h.device
        current = self.normalizer.transform(state.to(device).reshape(1, -1)).expand(n * p, -1)
        actions = torch.eye(n, device=device).repeat_interleave(p, dim=0)
        with torch.no_grad():
            h = self.model.transition(self.h.expand(n * p, -1), self.z.expand(n * p, -1), actions, current)
            _, mean, std = self.model.compute_prior(h)
            noise = torch.randn(p, self.model.latent_dim, device=device,
                generator=torch.Generator(device=device).manual_seed(self.seed + self.events)).repeat(n, 1)
            pred = self.model.predict(h, mean + std * noise)
            samples = torch.expm1(pred['latency']).reshape(n, p).clamp_min(0)
            remaining = float(state[9]) if remaining_deadline_s is None else remaining_deadline_s
            values = dict(latency_s=samples.mean(1), cvar_s=samples.topk(max(1, int(np.ceil(p * .25))), dim=1).values.mean(1),
                latency_samples_s=samples,
                quality=pred['quality_prob'].reshape(n, p).mean(1),
                violation=pred['constraint_violation_prob'].reshape(n, p).mean(1),
                deadline_probability=(samples <= remaining).float().mean(1))
        if not all(torch.isfinite(value).all() for value in values.values()):
            raise FloatingPointError('Nonfinite frozen forecasts')
        return {key: value.detach().cpu() for key, value in values.items()}

    def commit(self, state, action):
        self.pending = (state.to(self.h.device).reshape(1, -1),
            torch.nn.functional.one_hot(torch.tensor([action], device=self.h.device), self.model.action_dim).float())
        self.events += 1
