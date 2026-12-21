"""Small, explicit RSSM training loop used by local checks and GPU jobs."""

from __future__ import annotations

from pathlib import Path
import copy

import torch

from .features import RunningNormalizer
from .rssm import RSSM


def train_rssm(
    model: RSSM,
    batch: dict[str, torch.Tensor],
    *,
    steps: int,
    checkpoint_path: Path,
    normalizer: RunningNormalizer,
    learning_rate: float = 1e-3,
    max_grad_norm: float = 5.0,
) -> list[float]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    normalizer.fit(batch["state"])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    batch_size = batch["state"].shape[0]
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(
            torch.zeros(batch_size, model.hidden_dim),
            torch.zeros(batch_size, model.latent_dim),
            batch["action"],
            normalizer.transform(batch["state"]),
            batch["observation"],
            generator=torch.Generator().manual_seed(step),
        )
        targets = {
            key: batch[key]
            for key in (
                "queue_state",
                "resource_state",
                "quality",
                "latency",
                "constraint_violation",
            )
        }
        loss = model.compute_loss(output["predictions"], targets, output["kl_div"])[
            "total_loss"
        ]
        if not torch.isfinite(loss):
            raise FloatingPointError("RSSM loss became non-finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        losses.append(float(loss.detach()))

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": "1.0",
            "model": model.state_dict(),
            "normalizer": normalizer.state_dict(),
            "model_config": {
                "state_dim": model.state_dim,
                "hidden_dim": model.hidden_dim,
                "latent_dim": model.latent_dim,
                "action_dim": model.action_dim,
                "observation_dim": model.observation_dim,
            },
        },
        checkpoint_path,
    )
    return losses


TARGET_KEYS = ('queue_state', 'resource_state', 'quality', 'latency', 'constraint_violation')


def _validate_sequences(model, batch):
    if model.observation_dim != model.state_dim:
        raise ValueError('Sequence observations must use the same feature contract as state')
    state = batch['state']
    if state.ndim != 3 or min(state.shape[:2]) <= 0 or state.shape[2] != model.state_dim:
        raise ValueError('State must be nonempty [episode, time, state_dim]')
    sizes = dict(action=model.action_dim, observation=model.observation_dim,
                 queue_state=1, resource_state=3, quality=1, latency=1, constraint_violation=1)
    for key, dimension in sizes.items():
        if batch[key].shape != (*state.shape[:2], dimension) or not torch.isfinite(batch[key]).all():
            raise ValueError(f'Sequence {key} shape or finite-value contract is invalid')
    if not torch.isfinite(state).all():
        raise ValueError('State must be finite')
    for key in ('quality', 'constraint_violation'):
        if ((batch[key] < 0) | (batch[key] > 1)).any():
            raise ValueError(f'{key} labels must be in [0,1]')


def _sequence_pass(model, batch, normalizer, *, seed, training, observation_mask=None):
    state = normalizer.transform(batch['state'])
    observation = normalizer.transform(batch['observation'])
    if observation_mask is not None:
        if observation_mask.shape != (model.observation_dim,) or observation_mask.dtype != torch.bool:
            raise ValueError('Observation mask must be a boolean feature vector')
        observation = observation.masked_fill(~observation_mask.to(observation.device), 0.)
    h = state.new_zeros(state.shape[0], model.hidden_dim)
    z = state.new_zeros(state.shape[0], model.latent_dim)
    generator = torch.Generator(device=state.device).manual_seed(seed)
    losses, predictions = [], {key: [] for key in ('queue_state', 'resource_state', 'quality_prob', 'latency', 'constraint_violation_prob')}
    for t in range(state.shape[1]):
        target = {key: batch[key][:, t] for key in TARGET_KEYS}
        # Forecast before consuming the future observation, then assimilate feedback.
        prior = model(h, z, batch['action'][:, t], state[:, t], generator=generator)
        posterior = model(h, z, batch['action'][:, t], state[:, t], observation[:, t], generator=generator)
        prior_loss = model.compute_loss(prior['predictions'], target, prior['kl_div'])['total_loss']
        if training:
            posterior_loss = model.compute_loss(posterior['predictions'], target, posterior['kl_div'])['total_loss']
            losses.append(prior_loss + posterior_loss)
        else:
            losses.append(prior_loss)
        h, z = posterior['h'], posterior['z']
        for key in predictions:
            predictions[key].append(prior['predictions'][key])
    return torch.stack(losses).mean(), {key: torch.stack(values, 1) for key, values in predictions.items()}


def evaluate_rssm_sequences(model, batch, normalizer, *, seed=2026, return_predictions=False, observation_mask=None):
    _validate_sequences(model, batch)
    model.eval()
    with torch.no_grad():
        loss, predictions = _sequence_pass(model, batch, normalizer, seed=seed, training=False, observation_mask=observation_mask)
    if not torch.isfinite(loss):
        raise FloatingPointError('World-model validation loss is non-finite')
    latency_s = torch.expm1(predictions['latency'])
    truth_s = torch.expm1(batch['latency'])
    metrics = dict(prior_loss=float(loss),
                   latency_mae_ms=float((latency_s - truth_s).abs().mean() * 1000),
                   queue_count_mae=float((torch.expm1(predictions['queue_state']) - torch.expm1(batch['queue_state'])).abs().mean()),
                   quality_brier=float(((predictions['quality_prob'] - batch['quality']) ** 2).mean()),
                   quality_binary_accuracy=float(((predictions['quality_prob'] >= .5) == batch['quality']).float().mean()),
                   constraint_brier=float(((predictions['constraint_violation_prob'] - batch['constraint_violation']) ** 2).mean()),
                   memory_fraction_mae=float((predictions['resource_state'][:, :, 1] - batch['resource_state'][:, :, 1]).abs().mean()))
    if not all(torch.isfinite(torch.tensor(value)) for value in metrics.values()):
        raise FloatingPointError('World-model forecast metrics are non-finite')
    result = dict(metrics=metrics)
    if return_predictions:
        result['predictions'] = {key: value.detach().cpu() for key, value in predictions.items()}
    return result


def train_rssm_sequences(model, train_batch, validation_batch, *, epochs, batch_size,
                         checkpoint_path, normalizer, learning_rate=3e-4,
                         patience=8, seed=2026, max_grad_norm=5., metadata=None, observation_mask=None):
    _validate_sequences(model, train_batch)
    _validate_sequences(model, validation_batch)
    if epochs <= 0 or batch_size <= 0 or patience <= 0:
        raise ValueError('epochs, batch size and patience must be positive')
    normalizer.fit(train_batch['state'].reshape(-1, model.state_dim))
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best, best_loss, stale, best_epoch, history = None, float('inf'), 0, 0, []
    generator = torch.Generator().manual_seed(seed)
    n = len(train_batch['state'])
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for b, indices in enumerate(torch.randperm(n, generator=generator).split(batch_size)):
            selected = {key: train_batch[key][indices.to(train_batch[key].device)] for key in ('state', 'observation', 'action', *TARGET_KEYS)}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _sequence_pass(model, selected, normalizer, seed=seed + epoch * n + b, training=True, observation_mask=observation_mask)
            if not torch.isfinite(loss):
                raise FloatingPointError('Recurrent RSSM loss is non-finite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate_rssm_sequences(model, validation_batch, normalizer, seed=seed, observation_mask=observation_mask)['metrics']
        row = dict(epoch=epoch, train_loss=sum(losses) / len(losses), **validation)
        history.append(row)
        print(f"wm epoch={epoch} train_loss={row['train_loss']:.4f} val_prior_loss={validation['prior_loss']:.4f} "
              f"latency_mae_ms={validation['latency_mae_ms']:.1f} quality_brier={validation['quality_brier']:.4f}")
        if validation['prior_loss'] < best_loss - 1e-4:
            best_loss, best_epoch, stale = validation['prior_loss'], epoch, 0
            best = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best)
    model.eval()
    checkpoint = dict(schema_version='replay_sequence_v1', training_protocol='recurrent_prior_supervision_v1',
                      model={key: value.cpu() for key, value in best.items()}, normalizer=normalizer.state_dict(),
                      model_config={key: getattr(model, key) for key in ('state_dim', 'hidden_dim', 'latent_dim', 'action_dim', 'observation_dim', 'beta')},
                      best_epoch=best_epoch, seed=seed, metadata=dict(metadata or {}))
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    return dict(best_epoch=best_epoch, history=history,
                validation=evaluate_rssm_sequences(model, validation_batch, normalizer, seed=seed,
                                                    observation_mask=observation_mask)['metrics'])
