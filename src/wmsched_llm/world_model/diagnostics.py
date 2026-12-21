"""Training-only reference forecasts and explicitly causal forecast diagnostics."""
from __future__ import annotations

import torch

from .replay import STATE_NAMES


def _linear_features(batch):
    return torch.cat([batch['state'].detach().cpu().double(),
                      batch['action'].detach().cpu().double(),
                      batch['baseline_latency'].detach().cpu().double()], dim=-1)


def fit_linear_baseline(dataset):
    """Ridge fit on observable training features, without validation labels."""
    batch = dataset['batches']['train']
    x = _linear_features(batch).reshape(-1, len(STATE_NAMES) + len(dataset['registry']) + 1)
    y = torch.expm1(batch['latency'].detach().cpu().double()).reshape(-1, 1)
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    design = torch.cat([torch.ones(len(x), 1, dtype=x.dtype), (x - mean) / std], dim=-1)
    penalty = torch.eye(design.shape[-1], dtype=x.dtype) * 1e-3
    penalty[0, 0] = 0
    weights = torch.linalg.solve(design.T @ design + penalty, design.T @ y)
    return dict(mean=mean, std=std, weights=weights)


def linear_latency(batch, fitted):
    x = _linear_features(batch)
    design = torch.cat([torch.ones(*x.shape[:-1], 1, dtype=x.dtype),
                        (x - fitted['mean']) / fitted['std']], dim=-1)
    return (design @ fitted['weights']).clamp_min(0).float()


def latency_metrics(predicted_s, truth_s, deadline_s):
    error = predicted_s - truth_s
    missed = (truth_s > deadline_s) & (predicted_s <= deadline_s)
    overloaded = truth_s > deadline_s
    return dict(mae_s=float(error.abs().mean()),
                p95_absolute_error_s=float(torch.quantile(error.abs().flatten(), .95)),
                bias_s=float(error.mean()), underprediction_over_5s=float((error < -5).float().mean()),
                deadline_miss_rate=float(missed.float().mean()),
                deadline_false_negative_rate=(float(missed.sum() / overloaded.sum()) if overloaded.any() else None))


def forecast_open_loop(model, current_state, h, z, actions, normalizer, *, seed):
    """No future observations: predict resource state, persist unknown request context.

    Actions are a supplied plan. Future request mix, arrivals and completion telemetry
    are persisted from the origin, not read from a future trace. This is a conditional
    persistence-scenario forecast, not a forecast with knowledge of future requests.
    """
    if current_state.shape[-1] != len(STATE_NAMES) or actions.ndim != 3 or actions.shape[1] < 1:
        raise ValueError('Open-loop forecast requires the replay state contract and a nonempty action plan')
    state = current_state.clone()
    generator = torch.Generator(device=state.device).manual_seed(seed)
    outputs = {key: [] for key in ('latency', 'queue_state', 'resource_state', 'quality_prob', 'constraint_violation_prob')}
    model.eval()
    with torch.no_grad():
        for step in range(actions.shape[1]):
            out = model(h, z, actions[:, step], normalizer.transform(state), generator=generator)
            h, z = out['h'], out['z']
            pred = out['predictions']
            for key in outputs:
                outputs[key].append(pred[key])
            # Only modeled resource channels are fed back; unobserved context persists.
            state = state.clone()
            state[:, 0] = torch.expm1(pred['queue_state'][:, 0].clamp(0, 20))
            state[:, 1] = torch.expm1(pred['resource_state'][:, 2].clamp(0, 20))
            state[:, 2] = pred['resource_state'][:, 0].clamp(0, 1)
            state[:, 3] = pred['resource_state'][:, 1].clamp_min(0)
            state[:, 11] = actions[:, step].argmax(-1) / max(model.action_dim - 1, 1)
    result = {key: torch.stack(values, 1) for key, values in outputs.items()}
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise FloatingPointError('Open-loop predictions became non-finite')
    return result


def evaluate_open_loop(model, batch, normalizer, *, horizons=(1, 3, 5), seed=2026):
    """Retrospective action-conditioned forecast; posterior used only before origin."""
    steps = batch['state'].shape[1]
    if not horizons or min(horizons) < 1 or max(horizons) > steps:
        raise ValueError('Forecast horizons must be within the sequence length')
    h = batch['state'].new_zeros(len(batch['state']), model.hidden_dim)
    z = batch['state'].new_zeros(len(batch['state']), model.latent_dim)
    feedback_generator = torch.Generator(device=h.device).manual_seed(seed)
    predictions, targets = {k: [] for k in horizons}, {k: [] for k in horizons}
    model.eval()
    with torch.no_grad():
        for origin in range(steps):
            horizon = min(max(horizons), steps - origin)
            result = forecast_open_loop(model, batch['state'][:, origin], h, z,
                batch['action'][:, origin:origin + horizon], normalizer, seed=seed + origin)
            for k in horizons:
                if k <= horizon:
                    predictions[k].append(torch.expm1(result['latency'][:, k - 1]))
                    targets[k].append(torch.expm1(batch['latency'][:, origin + k - 1]))
            # Feedback is available only after the current origin's forecast ends.
            out = model(h, z, batch['action'][:, origin], normalizer.transform(batch['state'][:, origin]),
                normalizer.transform(batch['observation'][:, origin]), generator=feedback_generator)
            h, z = out['h'], out['z']
    report = {}
    for k in horizons:
        pred, truth = torch.stack(predictions[k], 1), torch.stack(targets[k], 1)
        deadline = batch['state'][:, :steps-k+1, STATE_NAMES.index('deadline_s'):STATE_NAMES.index('deadline_s')+1]
        report[str(k)] = dict(samples=pred.numel(), **latency_metrics(pred, truth, deadline))
    return report


def workload_summary(rows, deadline_s):
    report = {}
    for phase, selected in rows.groupby('replay_split'):
        groups = {}
        for load, part in selected.groupby('offered_load'):
            episodes = part.drop_duplicates('episode')
            groups[str(load)] = dict(transitions=len(part), episodes=len(episodes),
                sampled_unique_requests=len(part[['dataset', 'request_id']].drop_duplicates()),
                mean_latency_s=float(part.total_latency_s.mean()), p95_latency_s=float(part.total_latency_s.quantile(.95)),
                deadline_violation_rate=float((part.total_latency_s > deadline_s).mean()),
                joint_violation_rate=float(part.constraint_violation.mean()),
                mean_queue_latency_s=float(part.queue_latency_s.mean()),
                mean_switch_proxy_s=float(part.switch_latency_s.mean()),
                mean_inference_s=float(part.measured_inference_latency_s.mean()),
                nominal_load_check_mean=float(episodes.nominal_load_check.mean()),
                realized_load_mean=float(episodes.realized_load.mean()))
        report[str(phase)] = groups
    return report
