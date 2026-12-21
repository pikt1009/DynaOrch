"""Joint state, authorized actions and observable feedback for resident nodes."""
from __future__ import annotations

import copy
import hashlib
import json
import math

import torch

from ..routing.resident_nodes import ResidentNodeEnvironment
from ..routing.residency_audit import make_nodes
from ..world_model.replay import STATE_NAMES


SCHEMA = 'multinode_world_model_v1'
OBSERVATION_PROTOCOL = 'resource_telemetry_only_v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def resolve_nodes(catalog, config):
    placement = config.get('placement')
    if placement is None:
        nodes = make_nodes(catalog, dict(service_multiplier=2., network_rtt_s=config['network_rtt_s']))
    else:
        nodes = copy.deepcopy(placement)
        for node in nodes:
            indices = []
            for key in node['instances']:
                if key not in catalog['registry']:
                    raise ValueError(f'Placement references an unknown profiled instance: {key}')
                indices.append(catalog['registry'].index(key))
            node['instances'] = indices
    trusted = config['trusted_node_ids']
    if (not isinstance(trusted, list) or any(not isinstance(key, str) for key in trusted)
            or not set(trusted).issubset({node['id'] for node in nodes})):
        raise ValueError('Trusted nodes must be explicit node identifiers in this topology')
    return nodes


def action_map(nodes, catalog):
    actions = [dict(kind='dispatch', node_index=n, node_id=node['id'],
                    registry_index=a, instance_key=catalog['registry'][a])
               for n, node in enumerate(nodes) for a in node['instances']]
    return actions + [dict(kind='reject')]


def state_names(nodes, actions):
    names = [f"{node['id']}.{name}" for node in nodes for name in STATE_NAMES]
    names += ['request_elapsed_s', 'probe_completed', 'private_request']
    names += [f'allowed_action_{i}' for i in range(len(actions))]
    return names


def contract(nodes, catalog, config):
    actions = action_map(nodes, catalog)
    return dict(schema=SCHEMA, nodes=nodes, actions=actions,
                state_names=state_names(nodes, actions), observation_protocol=OBSERVATION_PROTOCOL,
                trusted_node_ids=list(config['trusted_node_ids']), privacy_fraction=config['privacy_fraction'],
                privacy_seed=int(config['seed']), privacy_protocol='caller_authorization_or_synthetic_hash_v1',
                decision_cost_s=config['decision_cost_s'], probe_budget_s=config['probe_budget_s'],
                probe_queue_budget_s=config['probe_queue_budget_s'], probe_tasks=config['probe_tasks'])


def validate_config(config):
    for key in ('service_ridge', 'quality_ridge', 'probe_budget_s', 'deadline_softness_s'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('decision_cost_s', 'probe_queue_budget_s'):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be nonnegative and finite')
    if not math.isfinite(config['privacy_fraction']) or not 0 <= config['privacy_fraction'] <= 1:
        raise ValueError('Privacy fraction must lie in [0,1]')
    modes = config['teacher_modes']
    if not modes or len(set(modes)) != len(modes) or set(modes) - {'queue_aware', 'explore', 'round_robin'}:
        raise ValueError('Invalid teacher trajectory modes')


class MultiNodeSession:
    def __init__(self, episode, catalog, nodes, config):
        self.config, self.nodes, self.catalog = config, nodes, catalog
        self.actions = action_map(nodes, catalog)
        self.names = state_names(nodes, self.actions)
        ep = dict(episode)
        count = len(ep['context'])
        private = ep.get('private_requests')
        if private is None:
            private = []
            for task, rid in zip(ep['datasets'], ep['request_ids']):
                tag = digest([config['seed'], task, rid])
                private.append(int(tag[:16], 16) / 2**64 < config['privacy_fraction'])
        if len(private) != count or any(type(flag) is not bool for flag in private):
            raise ValueError('Private-request authorization flags must be explicit booleans')
        self.private = private
        known = {node['id'] for node in nodes}
        previous = ep.get('allowed_nodes', [list(known) for _ in range(count)])
        if (len(previous) != count or any(not isinstance(row, list) or not set(row).issubset(known) for row in previous)):
            raise ValueError('Invalid caller-provided node authorization')
        ep['allowed_nodes'] = [sorted(set(row) & (set(config['trusted_node_ids']) if flag else known))
                               for row, flag in zip(previous, private)]
        cat = dict(catalog, probe_budget_s=config['probe_budget_s'])
        self.env = ResidentNodeEnvironment(ep, cat, nodes, probe_queue_budget_s=config['probe_queue_budget_s'])

    def mask(self):
        allowed = set(self.env.targets())
        flags = [(item['node_index'], item['registry_index']) in allowed for item in self.actions[:-1]]
        return torch.tensor(flags + [not any(flags)], dtype=torch.bool)

    def state(self):
        parts = [self.env.node_state(n) for n in range(len(self.nodes))]
        elapsed = self.env.now - float(self.env.episode['arrivals'][self.env.cursor])
        parts += [torch.tensor([elapsed, float(self.env.cursor in self.env.probed), float(self.private[self.env.cursor])]),
                  self.mask().float()]
        return torch.cat(parts)

    def feedback(self):
        # Posterior observations never include the next unknown request or answer.
        out = torch.zeros(len(self.names))
        for n in range(len(self.nodes)):
            state = self.env.node_state(n)
            for index in (0, 1, 2, 3, 10):
                out[n*17 + index] = state[index]
        return out

    def begin_decision(self, *, enable_probe=True):
        self.env.clock = self.env.now + self.config['decision_cost_s']
        task = self.env.episode['datasets'][self.env.cursor]
        status = 'disabled' if not enable_probe else 'task_disabled'
        before = self.env.cursor in self.env.probe_results
        if enable_probe and task in self.config['probe_tasks']:
            status = self.env.probe_status()
            self.env.maybe_probe()
        info = self.env.probe_results.get(self.env.cursor, {})
        attempted = self.env.cursor in self.env.probe_results and not before
        return dict(probe_status=info.get('status', status), probe_attempted=attempted)

    def step(self, action):
        if not isinstance(action, int) or not 0 <= action < len(self.actions) or not self.mask()[action]:
            raise ValueError('Action is masked by residency, health or authorization')
        item, t = self.actions[action], self.env.cursor
        if item['kind'] == 'reject':
            ep, now = self.env.episode, self.env.now
            row = dict(step=t, request_id=ep['request_ids'][t], dataset=ep['datasets'][t],
                node_id=None, action=-1, instance_key='reject', arrival_s=float(ep['arrivals'][t]),
                routing_at_s=now, start_s=now, finish_s=now, latency_s=now-float(ep['arrivals'][t]),
                deadline_s=float(ep['context'][t, 9]), quality=0., joint_satisfied=0.,
                probe_s=0., used_probe=False, switch_s=0., switched=False)
            self.env.records.append(row)
            self.env.cursor += 1
        else:
            row = self.env.step((item['node_index'], item['registry_index']))
        row.update(joint_action=action, rejected=item['kind'] == 'reject',
                   private_request=self.private[t], safety_violation=0)
        return row
