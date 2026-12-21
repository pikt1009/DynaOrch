"""Causal fixed-residency logical nodes; not a physical edge-cloud benchmark."""
from __future__ import annotations

import copy
import math

import torch

from .replay import RoutingEnvironment
from .service_time import estimate_service_s


class ResidentNodeEnvironment:
    def __init__(self, episode, catalog, nodes, *, probe_queue_budget_s=0., legacy_reload=False):
        validated = RoutingEnvironment(episode, catalog)
        self.episode, self.catalog = episode, catalog
        self.nodes = copy.deepcopy(nodes)
        self.cursor, self.clock = 0, 0.
        self.records, self.probed, self.probe_results = [], set(), {}
        self.probe_count, self.previous_target = 0, None
        self.legacy_reload = legacy_reload
        self.probe_queue_budget_s = float(probe_queue_budget_s)
        if not math.isfinite(self.probe_queue_budget_s) or self.probe_queue_budget_s < 0:
            raise ValueError('Probe queue budget must be finite and nonnegative')
        if not nodes or len({node['id'] for node in nodes}) != len(nodes):
            raise ValueError('Nodes require unique identifiers')
        total_budget = 0.
        self.jobs, self.ready = [], []
        n = len(episode['context'])
        stage2 = episode['stage2_probabilities']
        if (stage2.shape != (n, 5) or not torch.isfinite(stage2).all() or (stage2 < 0).any()
                or not torch.allclose(stage2.sum(1), torch.ones(n), atol=1e-5)
                or episode['probe_latency_s'].shape != (n,)
                or not torch.isfinite(episode['probe_latency_s']).all()
                or (episode['probe_latency_s'] < 0).any() or episode['probe_eligible'].shape != (n,)):
            raise ValueError('Invalid cached probe features or latency contract')
        for node in self.nodes:
            indices = node['instances']
            if (not indices or len(set(indices)) != len(indices)
                    or any(not isinstance(i, int) or not 0 <= i < len(catalog['registry']) for i in indices)):
                raise ValueError('Node instances must be distinct valid registry indices')
            if not validated.outcome_coverage[indices].all():
                raise ValueError('Every deployed resident instance requires measured outcome coverage')
            for field in ('memory_budget_mb', 'service_multiplier', 'network_rtt_s'):
                value = float(node[field])
                if not math.isfinite(value) or value < 0 or (field != 'network_rtt_s' and value == 0):
                    raise ValueError(f'Invalid node {field}')
            memory = float(catalog['memory_mb'][indices].sum())
            if memory > node['memory_budget_mb']:
                raise ValueError('Summed resident memory exceeds node budget')
            total_budget += node['memory_budget_mb']
            self.jobs.append([])
            self.ready.append(float(catalog['load_s'][indices].sum()))
        if total_budget > float(catalog['memory_budget_mb']) + 1e-6:
            raise ValueError('Node budgets exceed aggregate memory budget')
        self.initial_load_cost_s = sum(self.ready)

    @property
    def done(self):
        return self.cursor == len(self.episode['context'])

    @property
    def now(self):
        index = min(self.cursor, len(self.episode['arrivals']) - 1)
        return max(self.clock, float(self.episode['arrivals'][index]))

    def targets(self):
        allowed = self.episode.get('allowed_nodes')
        allowed = None if allowed is None else allowed[self.cursor]
        return [(n, a) for n, node in enumerate(self.nodes)
                if node.get('healthy', True) and (allowed is None or node['id'] in allowed)
                for a in node['instances']]

    def node_state(self, node_index):
        node, now = self.nodes[node_index], self.now
        jobs = self.jobs[node_index]
        pending = [job for job in jobs if job['finish_s'] > now]
        running = next((job for job in pending if job['start_s'] <= now), None)
        work = max(self.ready[node_index] - now, 0.)
        work += sum(job['estimated_s'] for job in pending if job is not running)
        if running is not None:
            work += max(running['estimated_s'] - (now - running['start_s']), 0.)
        completed = [job for job in jobs if job['finish_s'] <= now and not job.get('is_probe')]
        state = self.episode['context'][min(self.cursor, len(self.episode['context']) - 1)].clone()
        memory = float(self.catalog['memory_mb'][node['instances']].sum())
        state[:4] = torch.tensor([len(pending), work, float(running is not None or now < self.ready[node_index]),
                                  memory / node['memory_budget_mb']])
        previous = 0. if not self.records else self.records[-1]['routing_at_s']
        state[4] = 0. if not self.records else now - previous
        arrivals = self.episode['arrivals'][:self.cursor + 1]
        state[5] = float(((arrivals >= now - 10) & (arrivals <= now)).sum()) / 10.
        state[10] = 0. if not completed else completed[-1]['latency_s']
        state[11] = -1. if not self.records else self.records[-1]['action'] / max(len(self.catalog['registry']) - 1, 1)
        if self.cursor in self.probed:
            state[12:] = self.episode['stage2_probabilities'][self.cursor]
        return state

    def estimates(self):
        services = estimate_service_s(self.episode['context'][self.cursor], self.catalog)
        elapsed = self.now - float(self.episode['arrivals'][self.cursor])
        result = {}
        for n, action in self.targets():
            node = self.nodes[n]
            reload_s = self._reload_cost(n, action)
            result[(n, action)] = (elapsed + float(self.node_state(n)[1]) + float(services[action])
                                    * node['service_multiplier'] + node['network_rtt_s'] + reload_s)
        return result

    def _reload_cost(self, n, action):
        # This intentionally incorrect charging model exists only as a diagnostic ablation.
        return (float(self.catalog['switch_s'][action]) if self.legacy_reload
                and self.previous_target is not None and self.previous_target != (n, action) else 0.)

    def _probe_node(self):
        index = self.catalog['probe_index']
        return next((n for n, node in enumerate(self.nodes) if index in node['instances']
                     and node.get('healthy', True) and node.get('probe_access', False)), None)

    def probe_status(self):
        if self.done or self.cursor in self.probe_results:
            return 'already_probed_or_done'
        if not bool(self.episode['probe_eligible'][self.cursor]):
            return 'confidence_or_task_guard'
        if self.probe_count >= int(len(self.episode['context']) * self.catalog['max_probe_fraction']):
            return 'quota'
        n = self._probe_node()
        if n is None:
            return 'not_resident_or_unhealthy'
        if (n, self.catalog['probe_index']) not in self.targets():
            return 'probe_forbidden'
        queue = float(self.node_state(n)[1])
        if queue > self.probe_queue_budget_s:
            return 'probe_queue_budget'
        estimates = self.estimates()
        deadline = float(self.episode['context'][self.cursor, 9])
        probe_bound = self.catalog['probe_budget_s'] + self.nodes[n]['network_rtt_s'] + queue
        if not estimates or min(estimates.values()) + probe_bound > deadline:
            return 'deadline_budget'
        return 'eligible'

    def maybe_probe(self):
        if self.probe_status() != 'eligible':
            return False
        t, now, n = self.cursor, self.now, self._probe_node()
        node = self.nodes[n]
        measured = float(self.episode['probe_latency_s'][t]) * node['service_multiplier']
        if not math.isfinite(measured) or measured < 0:
            raise ValueError('Probe latency must be finite and nonnegative')
        free = self.jobs[n][-1]['finish_s'] if self.jobs[n] else self.ready[n]
        deadline = float(self.episode['context'][t, 9]) + float(self.episode['arrivals'][t])
        start = max(now + node['network_rtt_s'] / 2., free)
        wait = max(start - now - node['network_rtt_s'] / 2., 0.)
        self.probe_count += 1
        wait_budget = min(self.probe_queue_budget_s, max(0., deadline - now - node['network_rtt_s']))
        if wait > wait_budget:
            self.clock = now + wait_budget + node['network_rtt_s']
            self.probe_results[t] = dict(status='queue_timeout', service_s=0., wait_s=wait_budget)
            return False
        budget = min(float(self.catalog['probe_budget_s']), max(0., deadline - start - node['network_rtt_s'] / 2.))
        duration = min(measured, budget)
        finish = start + duration
        self.jobs[n].append(dict(start_s=start, finish_s=finish, estimated_s=duration, is_probe=True))
        self.clock = finish + node['network_rtt_s'] / 2.
        success = budget > 0 and measured <= budget
        self.probe_results[t] = dict(status='used' if success else 'timeout', service_s=duration, wait_s=wait)
        if success:
            self.probed.add(t)
        return success

    def step(self, target):
        if self.done or target not in self.targets():
            raise ValueError('Target is not a permitted resident instance')
        n, action = target
        node, t, now = self.nodes[n], self.cursor, self.now
        arrival = float(self.episode['arrivals'][t])
        free = self.jobs[n][-1]['finish_s'] if self.jobs[n] else self.ready[n]
        start = max(now + node['network_rtt_s'] / 2., free)
        switch = self._reload_cost(n, action)
        inference = float(self.episode['inference_s'][t, action]) * node['service_multiplier']
        finish = start + switch + inference
        latency = finish + node['network_rtt_s'] / 2. - arrival
        quality = float(self.episode['quality'][t, action] >= 1 - 1e-9)
        probe = self.probe_results.get(t, {})
        row = dict(step=t, request_id=self.episode['request_ids'][t], dataset=self.episode['datasets'][t],
                   action=action, node_id=node['id'], instance_key=self.catalog['registry'][action],
                   arrival_s=arrival, routing_at_s=now, start_s=start, finish_s=finish,
                   inference_s=inference, switch_s=switch, switched=switch > 0,
                   forwarded=self.previous_target is not None and self.previous_target != target,
                   probe_s=probe.get('service_s', 0.), probe_wait_s=probe.get('wait_s', 0.),
                   used_probe=t in self.probed, quality=quality, latency_s=latency,
                   deadline_s=float(self.episode['context'][t, 9]),
                   joint_satisfied=float(quality == 1 and latency <= float(self.episode['context'][t, 9])),
                   estimated_s=float(estimate_service_s(self.episode['context'][t], self.catalog)[action])
                   * node['service_multiplier'] + switch)
        self.jobs[n].append(row)
        self.records.append(row)
        self.previous_target, self.cursor = target, t + 1
        return row

    def drain(self):
        if not self.done:
            raise RuntimeError('Finish every request before collecting feedback')
        self.clock = max([self.clock, *self.ready, *(job['finish_s'] for jobs in self.jobs for job in jobs)])
        return self.records
