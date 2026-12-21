"""Frozen training-only service estimates; live inputs contain length priors only."""
from __future__ import annotations

import hashlib
import json

import torch

SERVICE_SCHEMA = 'training_task_length_service_v1'


def fit_service_times(dataset, *, ridge=10.):
    if not 0 < ridge < float('inf'):
        raise ValueError('Service ridge must be positive and finite')
    unique = {}
    for ep in dataset['episodes']['train']:
        for t, (task, rid) in enumerate(zip(ep['datasets'], ep['request_ids'])):
            item = (ep['context'][t, 7:9].double(), ep['inference_s'][t].double())
            if not all(torch.isfinite(value).all() for value in item) or (item[1] <= 0).any():
                raise ValueError('Service fit requires finite features and positive training durations')
            key = (task, rid)
            if key in unique and not all(torch.equal(a, b) for a, b in zip(item, unique[key])):
                raise ValueError('Repeated training request has conflicting service features/outcomes')
            unique[key] = item
    if not unique:
        raise ValueError('Service fit needs training requests')
    result = dict(schema=SERVICE_SCHEMA, registry=list(dataset['catalog']['registry']),
                  unique_training_requests=len(unique), tasks={})
    for task in sorted({key[0] for key in unique}):
        items = [value for key, value in sorted(unique.items()) if key[0] == task]
        x, y = torch.stack([item[0] for item in items]), torch.stack([item[1] for item in items])
        mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
        design = torch.cat((torch.ones(len(x), 1), (x - mean) / std), -1)
        penalty = torch.eye(design.shape[-1], dtype=torch.double) * ridge
        penalty[0, 0] = 0
        weights = torch.linalg.solve(design.T @ design + penalty, design.T @ y)
        result['tasks'][task] = dict(mean=mean, std=std, weights=weights,
            feature_min=x.min(0).values, feature_max=x.max(0).values, samples=len(x),
            mean_service_s=y.mean(0), training_mae_s=(design @ weights - y).abs().mean(0))
    return result


def estimate_service_s(state, catalog):
    fit = catalog.get('service_model')
    if fit is None:
        return catalog['mean_service_s'].clone()
    if fit.get('schema') != SERVICE_SCHEMA or fit['registry'] != catalog['registry']:
        raise ValueError('Service estimate schema/candidate order mismatch')
    task = {0: 'gsm8k', 1: 'mbpp'}.get(float(state[6]))
    if task not in fit['tasks']:
        raise ValueError('No training service fit for this task')
    model = fit['tasks'][task]
    x = state[7:9].detach().cpu().double().clamp(model['feature_min'], model['feature_max'])
    design = torch.cat((torch.ones(1), (x - model['mean']) / model['std']))
    estimate = (design @ model['weights']).float().clamp_min(.01)
    if not torch.isfinite(estimate).all():
        raise FloatingPointError('Nonfinite service prediction')
    return estimate


def service_contract(catalog):
    fit = catalog.get('service_model')
    if fit is None:
        return None
    def serializable(value):
        if torch.is_tensor(value):
            return value.tolist()
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items()}
        return value
    digest = hashlib.sha256(json.dumps(serializable(fit), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return dict(schema=SERVICE_SCHEMA, fit_sha256=digest)
