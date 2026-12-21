"""Frozen training-residual CDFs, not guaranteed risk bounds or online labels."""
from __future__ import annotations

import math

import torch

from .residual import pack_batch


PROTOCOL = 'train_task_action_latency_residual_ecdf_v1'
TASKS = {'gsm8k': 0, 'mbpp': 1}


class LatencyRisk:
    def __init__(self, groups, *, reject_index):
        if type(reject_index) is not int or reject_index < 1 or not groups:
            raise ValueError('Invalid latency risk action contract')
        self.reject_index, self.groups = reject_index, {}
        for key, values in groups.items():
            value = torch.as_tensor(values).detach().float().cpu().flatten().clone()
            if (len(key) != 2 or key[0] not in (0, 1) or not 0 <= key[1] < reject_index
                    or not len(value) or not torch.isfinite(value).all()):
                raise ValueError('Finite training residual groups required')
            self.groups[key] = value.sort().values.contiguous()
        self.pooled = torch.cat(list(self.groups.values())).sort().values.contiguous()

    def state(self):
        return dict(protocol=PROTOCOL, reject_index=self.reject_index,
                    groups={f'{k[0]}:{k[1]}': v.tolist() for k, v in sorted(self.groups.items())},
                    missing_group_fallback='pooled_training_dispatch_residuals')

    @classmethod
    def from_state(cls, state):
        if state.get('protocol') != PROTOCOL:
            raise ValueError('Invalid latency risk checkpoint protocol')
        groups = {}
        for key, values in state['groups'].items():
            task, separator, action = key.partition(':')
            if not separator or not task.isdigit() or not action.isdigit():
                raise ValueError('Invalid latency risk group key')
            groups[(int(task), int(action))] = torch.tensor(values)
        return cls(groups, reject_index=state['reject_index'])

    def apply(self, forecast, task, deadline):
        latency = forecast['latency_s']
        if (task not in TASKS or latency.shape != (self.reject_index+1,)
                or not torch.isfinite(latency).all() or (latency < 0).any()
                or not math.isfinite(float(deadline)) or float(deadline) <= 0):
            raise ValueError('Invalid current latency risk query')
        probabilities = torch.empty_like(latency)
        for action in range(self.reject_index):
            residuals = self.groups.get((TASKS[task], action), self.pooled)
            margin = residuals.new_tensor(float(deadline)-float(latency[action]))
            probabilities[action] = int(torch.searchsorted(residuals, margin, right=True))/len(residuals)
        probabilities[-1] = float(latency[-1] <= deadline)
        # Product assumes conditional quality/timing independence; no safety guarantee.
        return dict(forecast, deadline_probability=probabilities,
                    constraint_prob=1-forecast['quality_prob']*probabilities)


@torch.no_grad()
def fit_latency_risk(data, predictor_bundle=None):
    """Chosen-action TRAIN predictions are formed before current feedback."""
    batch = pack_batch(data, 'train')
    if predictor_bundle is None:
        predicted = batch['baseline_s']
    else:
        device = predictor_bundle.device
        inputs = {k: v.to(device) for k, v in batch.items()}
        predicted = predictor_bundle.model(
            inputs, predictor_bundle.normalization, latency_only=True)['latency_s'].cpu()
    residuals = (batch['latency_s']-predicted).squeeze(-1)
    chosen = data['batches']['train']['action'].argmax(-1)
    tasks = data['batches']['train']['state'][..., 6]
    reject = len(data['actions'])-1
    groups = {}
    for code in (0, 1):
        for action in range(reject):
            selected = (tasks == code) & (chosen == action)
            if selected.any():
                groups[(code, action)] = residuals[selected]
    return LatencyRisk(groups, reject_index=reject)
