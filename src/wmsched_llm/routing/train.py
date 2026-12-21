"""Train/evaluate causal GRPO routing with frozen H=1 forecast controls."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import torch
import yaml

from ..world_model.diagnostics import fit_linear_baseline, linear_latency
from ..world_model.features import RunningNormalizer
from ..world_model.replay import sha256, STATE_NAMES
from ..world_model.rssm import RSSM
from .grpo import GRPORouter
from .prepare import ROUTING_SCHEMA
from .replay import ForecastAdapter, RoutingEnvironment
from .service_time import estimate_service_s, service_contract


def _quality_features(state):
    return torch.cat((state[..., 7:9], state[..., 12:17]), dim=-1).cpu().double()


def fit_shared_quality(dataset, *, ridge=1.):
    """Fit small per-task ridge heads on unique TRAIN requests, never test labels."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Quality ridge must be positive')
    unique = {}
    for ep in dataset['episodes']['train']:
        for i, (task, request_id) in enumerate(zip(ep['datasets'], ep['request_ids'])):
            key = (task, request_id)
            value = (_quality_features(ep['context'][i]), (ep['quality'][i] >= 1 - 1e-9).double())
            if key in unique:
                old = unique[key]
                if not all(torch.equal(a, b) for a, b in zip(old, value)):
                    raise ValueError('Repeated training request has conflicting quality/features')
            unique[key] = value
    fitted = dict(unique_requests=len(unique), weights={}, mean={}, std={})
    for task in sorted({key[0] for key in unique}):
        selected = [value for key, value in sorted(unique.items()) if key[0] == task]
        x, y = torch.stack([row[0] for row in selected]), torch.stack([row[1] for row in selected])
        mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
        design = torch.cat((torch.ones(len(x), 1), (x - mean) / std), dim=-1)
        penalty = torch.eye(design.shape[-1], dtype=torch.double) * ridge
        penalty[0, 0] = 0
        fitted['weights'][task] = torch.linalg.solve(design.T @ design + penalty, design.T @ y)
        fitted['mean'][task], fitted['std'][task] = mean, std
    return fitted


def shared_quality(state, task, fitted):
    if task not in fitted['weights']:
        raise ValueError(f'No training quality estimate for task: {task}')
    x = _quality_features(state)
    design = torch.cat((torch.ones(1), (x - fitted['mean'][task]) / fitted['std'][task]))
    return (design @ fitted['weights'][task]).clamp(0, 1).float()


def forecast_reward(forecast, deadline, switching, config):
    """Expected immediate reward plus optional upper-tail latency penalty.

    Quality and deadline probability are multiplied as a factorized estimate,
    not asserted to be an exactly calibrated joint success probability.
    """
    q, latency = forecast['quality'], forecast['latency_s']
    latency_penalty = ((forecast['latency_samples_s'] / deadline).clamp(max=4).mean(-1)
                       if 'latency_samples_s' in forecast else (latency / deadline).clamp(max=4))
    return (config['joint_weight'] * q * forecast['deadline_probability']
            + config['quality_weight'] * q
            - config['latency_weight'] * latency_penalty
            - config['switch_weight'] * switching / deadline
            - config['risk_weight'] * (forecast['cvar_s'] - latency).clamp_min(0) / deadline)


def static_reference(dataset, config):
    scores = []
    for action in range(len(dataset['catalog']['registry'])):
        if dataset['catalog']['memory_mb'][action] > dataset['catalog']['memory_budget_mb']:
            scores.append(None)
            continue
        records = _static_rollout(dataset, dataset['episodes']['train'], action)
        scores.append(float(np.mean([_reward(row, config) for row in records])))
    if all(score is None for score in scores):
        raise ValueError('No static candidate fits memory')
    action = max((i for i, score in enumerate(scores) if score is not None), key=lambda i: scores[i])
    validation = _static_rollout(dataset, dataset['episodes']['validation'], action)
    return action, dict(selection_split='train', selection_metric='mean_reward', action=action,
        instance_key=dataset['catalog']['registry'][action], training_rewards=scores,
        validation=_metrics(validation),
        validation_mean_reward=float(np.mean([_reward(row, config) for row in validation])))


def _static_rollout(dataset, episodes, action):
    records = []
    for episode_id, ep in enumerate(episodes):
        env = RoutingEnvironment(ep, dataset['catalog'])
        while not env.done:
            row = env.step(action)
            row.update(episode=episode_id, offered_load=ep['offered_load'],
                       forecast_changed_action=False, decision_compute_ms=0., probe_status='not_needed')
            records.append(row)
        env.drain()
    return records


def _resource_features(state, catalog, switching, forecast=None):
    n = len(catalog['registry'])
    parts = [state.cpu().double().expand(n, -1), torch.eye(n, dtype=torch.double),
             (state[1] + estimate_service_s(state, catalog) + switching).double()[:, None],
             switching.double()[:, None]]
    if forecast is not None:
        parts.extend([forecast['latency_s'].double()[:, None],
                      (forecast['cvar_s'] - forecast['latency_s']).double()[:, None]])
    return torch.cat(parts, dim=-1)


def _ridge_fit(x, y, ridge):
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    design = torch.cat((torch.ones(len(x), 1), (x - mean) / std), -1)
    penalty = torch.eye(design.shape[-1], dtype=torch.double) * ridge
    penalty[0, 0] = 0
    weights = torch.linalg.solve(design.T @ design + penalty, design.T @ y)
    return dict(mean=mean, std=std, weights=weights,
                training_fit_mae_s=float((design @ weights - y).abs().mean()))


def _ridge_predict(x, fit):
    design = torch.cat((torch.ones(len(x), 1), (x - fit['mean']) / fit['std']), -1)
    return (design @ fit['weights']).reshape(-1).float().clamp_min(0)


def fit_resource_correction(dataset, model, normalizer, config, static_action):
    """Same train-only all-candidate targets for WM and nonrecurrent ridge controls.

    This corrects the frozen decoder, not the RSSM weights. Counterfactual latency
    is a training target; it is never read by the routing-time prediction path.
    """
    count = int(config['resource_calibration_episodes'])
    if count < 1 or count > len(dataset['episodes']['train']):
        raise ValueError('Resource calibration episodes must fit the training partition')
    ids = np.random.default_rng(config['seed']).permutation(len(dataset['episodes']['train']))[:count]
    features = {'world_model': [], 'linear': []}
    targets, raw_errors = [], []
    for ep_id in ids:
        ep = dataset['episodes']['train'][int(ep_id)]
        env = RoutingEnvironment(ep, dataset['catalog'])
        predictor = ForecastAdapter(model, normalizer, particles=config['particles'], seed=config['seed'] + int(ep_id) * 1000)
        while not env.done:
            state = env.state()
            predictor.observe(state)
            forecast = predictor.predict(state)
            costs = env.switch_costs()
            # Collect labels for every memory-feasible arm, with identical resource
            # snapshots and targets for both resource predictors.
            allowed = env.action_mask()
            actions = torch.where(allowed)[0].tolist()
            truth = torch.tensor([env.counterfactual(a)['latency_s'] for a in actions], dtype=torch.double)[:, None]
            features['linear'].append(_resource_features(state, dataset['catalog'], costs)[allowed])
            features['world_model'].append(_resource_features(state, dataset['catalog'], costs, forecast)[allowed])
            targets.append(truth)
            raw_errors.append((forecast['latency_s'][allowed].double()[:, None] - truth).abs())
            env.step(static_action)
            predictor.commit(state, static_action)
        env.drain()
    y = torch.cat(targets)
    result = {name: _ridge_fit(torch.cat(rows), y, config.get('resource_ridge', 10.))
              for name, rows in features.items()}
    result['audit'] = dict(selection_split='train', episodes=count, candidate_targets=len(y),
        calibration_seed=int(config['seed']), selected_episode_ids=[int(i) for i in ids],
        reference_action=static_action, raw_world_model_training_mae_s=float(torch.cat(raw_errors).mean()),
        corrected_mean_training_fit_mae_s=result['world_model']['training_fit_mae_s'],
        linear_training_fit_mae_s=result['linear']['training_fit_mae_s'],
        note='Training fit error is not held-out performance; bounded particle spread remains uncalibrated.')
    return result


def correct_latency_particles(forecast, corrected_mean, known_overhead, remaining_deadline):
    result = dict(forecast)
    target = corrected_mean.clamp_min(known_overhead)
    centered = forecast['latency_samples_s'] - forecast['latency_samples_s'].mean(-1, keepdim=True)
    lower_tail = (-centered.min(-1).values).clamp_min(1e-12)
    # Shrink spread when necessary to obey the known-overhead floor without
    # changing the corrected mean. This is a bounded heuristic, not calibration.
    scale = ((target - known_overhead) / lower_tail).clamp(max=1)
    samples = (target[:, None] + centered * scale[:, None]).clamp_min(known_overhead[:, None])
    result.update(latency_samples_s=samples, latency_s=samples.mean(-1),
        cvar_s=samples.topk(max(1, int(np.ceil(samples.shape[-1] * .25))), dim=-1).values.mean(-1),
        deadline_probability=(samples <= remaining_deadline).float().mean(-1))
    return result


def _reward(record, config):
    scale = record['deadline_s']
    return (config['joint_weight'] * record['joint_satisfied'] + config['quality_weight'] * record['quality']
            - config['latency_weight'] * min(record['latency_s'] / scale, 4.)
            - config['switch_weight'] * record['switch_s'] / scale)


def _metrics(records):
    frame = pd.DataFrame(records)
    result = dict(requests=len(frame), quality_success_rate=float(frame.quality.mean()),
        joint_satisfaction_rate=float(frame.joint_satisfied.mean()),
        cumulative_switching_cost_s=float(frame.loc[frame.switched, 'switch_s'].sum()),
        mean_latency_s=float(frame.latency_s.mean()), p95_latency_s=float(frame.latency_s.quantile(.95)),
        deadline_satisfaction_rate=float((frame.latency_s <= frame.deadline_s).mean()),
        probe_rate=float(frame.used_probe.mean()), cumulative_probe_cost_s=float(frame.probe_s.sum()),
        total_configuration_overhead_s=float(frame.switch_s.sum()),
        switch_count=int(frame.switched.sum()), forecast_changed_action_rate=float(frame.forecast_changed_action.mean()),
        mean_decision_compute_ms=float(frame.decision_compute_ms.mean()))
    counts = frame.instance_key.value_counts()
    result.update(selected_candidates=int(len(counts)), dominant_candidate=str(counts.index[0]),
                  dominant_action_fraction=float(counts.iloc[0] / len(frame)),
                  action_counts={str(key): int(count) for key, count in counts.items()})
    if 'probe_status' in frame:
        result['probe_gate_counts'] = {str(key): int(count) for key, count in frame.probe_status.value_counts().items()}
    return result


def _bias(env, state, method, predictor, linear, dataset, config, quality_fit=None, resource_fit=None):
    n = len(dataset['catalog']['registry'])
    if config.get('scoring_protocol', 'legacy_v1') == 'shared_quality_reward_v2':
        elapsed = env.now - float(env.episode['arrivals'][env.cursor])
        forecast_state = state.clone()
        forecast_state[12:] = env.episode['context'][env.cursor, 12:]
        if method == 'world_model':
            forecast = predictor.predict(forecast_state, remaining_deadline_s=float(state[9]) - elapsed)
            if resource_fit is not None:
                costs = env.switch_costs()
                corrected = _ridge_predict(_resource_features(forecast_state, dataset['catalog'], costs, forecast), resource_fit['world_model'])
                forecast = correct_latency_particles(forecast, corrected, costs, float(state[9]) - elapsed)
        else:
            costs = env.switch_costs()
            latency = state[1] + env.service_times() + costs
            if method == 'linear':
                if resource_fit is not None:
                    latency = _ridge_predict(_resource_features(forecast_state, dataset['catalog'], costs), resource_fit['linear']).clamp_min(costs)
                else:
                    batch = dict(state=state.reshape(1, 1, -1).repeat(1, n, 1),
                        action=torch.eye(n).reshape(1, n, n), baseline_latency=latency.reshape(1, n, 1))
                    latency = linear_latency(batch, linear).reshape(n)
            forecast = dict(latency_s=latency, cvar_s=latency,
                            deadline_probability=(latency + elapsed <= state[9]).float())
        # This fit was trained on Stage-1 probabilities. Do not silently substitute
        # Stage-2 feature sources; the GRPO state still receives valid probe output.
        quality_context = env.episode['context'][env.cursor]
        forecast['quality'] = shared_quality(quality_context, env.episode['datasets'][env.cursor], quality_fit)
        forecast['latency_s'] = forecast['latency_s'] + elapsed
        forecast['cvar_s'] = forecast['cvar_s'] + elapsed
        if 'latency_samples_s' in forecast:
            forecast['latency_samples_s'] = forecast['latency_samples_s'] + elapsed
        values = forecast_reward(forecast, float(state[9]), env.switch_costs(), config)
        return (config['forecast_weight'] * values).clamp(-5, 5).detach()
    if method == 'none':
        return torch.zeros(n)
    elapsed = env.now - float(env.episode['arrivals'][env.cursor])
    if method == 'world_model':
        forecast = predictor.predict(state)
    else:
        costs = env.switch_costs()
        batch = dict(state=state.reshape(1, 1, -1).repeat(1, n, 1),
            action=torch.eye(n).reshape(1, n, n),
            baseline_latency=(state[1] + dataset['catalog']['mean_service_s'] + costs).reshape(1, n, 1))
        latency = linear_latency(batch, linear).reshape(n)
        task = env.episode['datasets'][env.cursor]
        quality = torch.tensor([dataset['quality_baseline'][task][key] for key in dataset['catalog']['registry']])
        forecast = dict(latency_s=latency, cvar_s=latency, quality=quality,
            violation=1-quality*(latency + elapsed <= state[9]).float())
    deadline = float(state[9])
    value = (forecast['quality'] - .2*(forecast['latency_s'] + elapsed)/deadline
        - config['risk_weight']*(forecast['cvar_s']-forecast['latency_s']).clamp_min(0)/deadline
        - .2*forecast['violation'] - config['switch_weight']*env.switch_costs()/deadline)
    return (config['forecast_weight'] * value).clamp(-5, 5).detach()


def rollout(router, dataset, episodes, model, normalizer, linear, config, *, method, training, seed, enable_probe=True,
            quality_fit=None, resource_fit=None, trajectory_sampling=False):
    if training and trajectory_sampling:
        raise ValueError('Choose one-step groups or whole-trajectory sampling, not both')
    device = next(router.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    records, tensors = [], {key: [] for key in ('states', 'actions', 'action_masks', 'rewards', 'group_ids', 'old_log_probs', 'logit_bias')}
    group_id = 0
    if config.get('scoring_protocol') == 'shared_quality_reward_v2' and quality_fit is None:
        quality_fit = fit_shared_quality(dataset, ridge=config.get('quality_ridge', 1.))
    epsilon = config.get('exploration_epsilon', 0.) if training or trajectory_sampling else 0.
    for episode_id, episode in enumerate(episodes):
        env = RoutingEnvironment(episode, dataset['catalog'])
        predictor = ForecastAdapter(model, normalizer, particles=config['particles'], seed=seed + episode_id * 1000) if method == 'world_model' else None
        episode_groups = []
        while not env.done:
            started = time.perf_counter()
            before_probe = env.state()
            if predictor is not None:
                predictor.observe(before_probe)
            probe_status = env.probe_status() if enable_probe else 'disabled'
            if enable_probe:
                env.maybe_probe()
                probe_status = env.probe_attempts.get(env.cursor, {}).get('status', probe_status)
            state = env.state()
            feature = normalizer.transform(state.to(device).reshape(1, -1))
            mask = env.action_mask().to(device).float().reshape(1, -1)
            bias = _bias(env, state, method, predictor, linear, dataset, config, quality_fit, resource_fit).to(device).reshape(1, -1)
            with torch.no_grad():
                plain = router(feature, mask)
                logits = router(feature, mask, logit_bias=bias, exploration_epsilon=epsilon)
                probabilities = logits.softmax(-1)[0]
                if training or trajectory_sampling:
                    size = config['group_size'] if training else 1
                    actions = torch.multinomial(probabilities, size, replacement=True, generator=generator)
                else:
                    actions = logits.argmax(-1)
                old = logits.log_softmax(-1)[0, actions].detach()
            if training:
                branches = [env.counterfactual(int(action)) for action in actions.tolist()]
                episode_groups.append((feature.detach(), mask, bias, actions, old, branches, group_id))
                group_id += 1
            if trajectory_sampling:
                tensors['states'].append(feature.detach())
                tensors['action_masks'].append(mask)
                tensors['logit_bias'].append(bias)
                tensors['actions'].append(actions)
                tensors['old_log_probs'].append(old)
            chosen = int(actions[0])
            record = env.step(chosen)
            record.update(episode=episode_id, offered_load=episode['offered_load'],
                probe_status='used' if record['used_probe'] else probe_status,
                forecast_changed_action=chosen != int(plain.argmax(-1)),
                decision_compute_ms=(time.perf_counter()-started)*1000)
            records.append(record)
            if predictor is not None:
                forecast_state = state.clone()
                if config.get('scoring_protocol') == 'shared_quality_reward_v2':
                    forecast_state[12:] = env.episode['context'][record['step'], 12:]
                predictor.commit(forecast_state, chosen)
        env.drain()
        # All rewards are collected after simulated execution. Branches are offline
        # scored counterfactuals, never an online choice based on unknown answers.
        for feature, mask, bias, actions, old, branches, gid in episode_groups:
            size = len(actions)
            tensors['states'].append(feature.expand(size, -1))
            tensors['action_masks'].append(mask.expand(size, -1))
            tensors['logit_bias'].append(bias.expand(size, -1))
            tensors['actions'].append(actions)
            tensors['old_log_probs'].append(old)
            tensors['rewards'].append(torch.tensor([_reward(row, config) for row in branches], device=device))
            tensors['group_ids'].append(torch.full((size,), gid, device=device, dtype=torch.long))
    batch = {key: torch.cat(value) for key, value in tensors.items() if value} if training or trajectory_sampling else None
    if training or trajectory_sampling:
        batch['exploration_epsilon'] = epsilon
    return records, batch


def collect_trajectory_groups(router, dataset, episodes, model, normalizer, linear, config, *,
                              method, seed, enable_probe=True, quality_fit=None, resource_fit=None):
    """GRPO over complete causal action sequences, analogous to token trajectories.

    Each sampled sequence executes its own queue and history. After drain, its
    mean episode reward is assigned to its actions within the episode's group.
    No future answer or timestamp is supplied to the policy at decision time.
    """
    records, batches = [], []
    for group, episode in enumerate(episodes):
        for sample in range(config['group_size']):
            rows, batch = rollout(router, dataset, [episode], model, normalizer, linear, config,
                method=method, training=False, trajectory_sampling=True,
                seed=seed + group*100000 + sample*1000, enable_probe=enable_probe,
                quality_fit=quality_fit, resource_fit=resource_fit)
            reward = float(np.mean([_reward(row, config) for row in rows]))
            device = batch['actions'].device
            batch['rewards'] = torch.full((len(rows),), reward, device=device)
            batch['group_ids'] = torch.full((len(rows),), group, dtype=torch.long, device=device)
            for row in rows:
                row.update(trajectory_group=group, trajectory_sample=sample)
            records.extend(rows)
            batches.append(batch)
    if not batches:
        raise ValueError('Trajectory groups require training episodes')
    merged = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0] if key != 'exploration_epsilon'}
    merged['exploration_epsilon'] = config.get('exploration_epsilon', 0.)
    return records, merged


def _artifact_path(value):
    """Read transferred relative Windows paths without rewriting hashed artifacts."""
    native = Path(value)
    if native.exists():
        return native
    portable = PureWindowsPath(value)
    if '\\' in str(value) and not portable.drive and not portable.root:
        candidate = Path(portable.as_posix())
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Frozen artifact not found: {value}')


def _load_frozen(dataset, device):
    path = _artifact_path(dataset['world_model_checkpoint'])
    anchor_path = _artifact_path(dataset['linear_baseline_anchor'])
    if (sha256(path) != dataset['metadata']['world_model_checkpoint_sha256']
            or sha256(anchor_path) != dataset['metadata']['world_model_dataset_sha256']):
        raise ValueError('Frozen world-model artifacts changed after routing preparation')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    contract = service_contract(dataset['catalog'])
    if (saved.get('metadata', {}).get('dataset_sha256') != sha256(anchor_path)
            or saved['metadata'].get('state_names') != STATE_NAMES
            or saved['metadata'].get('queue_work_contract') != contract):
        raise ValueError('World-model state/queue-work contract changed; retrain and bind the matching checkpoint')
    model = RSSM(**saved['model_config']).to(device)
    model.load_state_dict(saved['model'])
    model.eval().requires_grad_(False)
    normalizer = RunningNormalizer(17)
    normalizer.mean, normalizer.std = saved['normalizer']['mean'], saved['normalizer']['std']
    anchor = torch.load(anchor_path, map_location='cpu', weights_only=True)
    return model, normalizer, fit_linear_baseline(anchor)


def initialize_from_static(router, action, *, margin=.5):
    """Training-selected prior, identical for every forecast control."""
    with torch.no_grad():
        output = router.policy_net[-1]
        output.weight.zero_()
        output.bias.zero_()
        output.bias[action] = margin
        router.reference_net.load_state_dict(router.policy_net.state_dict())


def run(args):
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    for name in ('epochs', 'episodes_per_epoch'):
        override = getattr(args, name)
        if override is not None:
            config[name] = override
    for name in ('epochs', 'episodes_per_epoch', 'update_epochs', 'group_size', 'particles', 'hidden_dim', 'patience', 'cpu_threads'):
        if int(config[name]) != config[name] or config[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if config['group_size'] < 2:
        raise ValueError('GRPO requires at least two sampled actions per group')
    for name in ('learning_rate', 'clip_ratio', 'kl_coef', 'risk_weight', 'forecast_weight', 'quality_weight', 'joint_weight', 'latency_weight', 'switch_weight'):
        if not np.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if config['learning_rate'] <= 0:
        raise ValueError('learning_rate must be positive')
    if config.get('training_feedback', 'one_step_counterfactual_v1') not in ('one_step_counterfactual_v1', 'trajectory_return_v1'):
        raise ValueError('Unknown training feedback protocol')
    if config.get('scoring_protocol', 'legacy_v1') not in ('legacy_v1', 'shared_quality_reward_v2'):
        raise ValueError('Unknown scoring protocol')
    if config.get('initialization', 'random') not in ('random', 'train_static'):
        raise ValueError('Unknown router initialization')
    margin = config.get('static_prior_margin', .5)
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('Static prior margin must be finite and nonnegative')
    epsilon = config.get('exploration_epsilon', 0.)
    if not np.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError('Exploration epsilon must be in [0, 1)')
    calibration_count = config.get('resource_calibration_episodes', 0)
    if int(calibration_count) != calibration_count or calibration_count < 0:
        raise ValueError('Resource calibration episode count must be a nonnegative integer')
    if not np.isfinite(config.get('resource_ridge', 10.)) or config.get('resource_ridge', 10.) <= 0:
        raise ValueError('Resource ridge must be positive')
    if args.risk_weight is not None:
        if not np.isfinite(args.risk_weight) or args.risk_weight < 0:
            raise ValueError('risk_weight override must be nonnegative')
        config['risk_weight'] = args.risk_weight
    torch.set_num_threads(config['cpu_threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    dataset = torch.load(args.dataset, map_location='cpu', weights_only=True)
    if dataset.get('schema') != ROUTING_SCHEMA:
        raise ValueError('Incompatible routing dataset schema')
    if config['episodes_per_epoch'] > len(dataset['episodes']['train']):
        raise ValueError('Requested more training episodes than available')
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    model, normalizer, linear = _load_frozen(dataset, args.device)
    print(f'GRPO device: {args.device}; horizon: 1; candidates: {len(dataset["catalog"]["registry"])}', flush=True)
    data_hash = sha256(args.dataset)
    results = {}
    seed = args.seed if args.seed is not None else int(config['seed'])
    methods = list(dict.fromkeys(args.methods))
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen evaluation requires --checkpoint')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if (saved.get('schema') != 'grpo_causal_replay_v1' or saved.get('dataset_sha256') != data_hash
                or saved.get('world_model_checkpoint_sha256') != dataset['metadata']['world_model_checkpoint_sha256']):
            raise ValueError('Router checkpoint dataset/forecaster mismatch')
        methods, config, seed = [saved['method']], saved['config'], saved['seed']
    quality_fit = (saved.get('shared_quality_fit') if args.evaluate_only else
                   fit_shared_quality(dataset, ridge=config.get('quality_ridge', 1.))) if config.get('scoring_protocol') == 'shared_quality_reward_v2' else None
    if args.evaluate_only and config.get('scoring_protocol') == 'shared_quality_reward_v2' and quality_fit is None:
        raise ValueError('V2 router checkpoint is missing the frozen shared quality fit')
    static_action, static_report = static_reference(dataset, config)
    resource_fit = None
    if config.get('resource_calibration_episodes', 0):
        config = dict(config, seed=seed)
        if config.get('scoring_protocol') != 'shared_quality_reward_v2':
            raise ValueError('Resource correction requires the shared V2 scoring protocol')
        if args.evaluate_only:
            resource_fit = saved.get('resource_fit')
            if resource_fit is None:
                raise ValueError('Router checkpoint is missing the frozen resource correction')
        else:
            started = time.perf_counter()
            resource_fit = fit_resource_correction(dataset, model, normalizer, config, static_action)
            print(f'Train-only resource correction: {resource_fit["audit"]}; elapsed_s={time.perf_counter()-started:.1f}', flush=True)
    warnings = []
    for method in methods:
        torch.manual_seed(seed)
        router = GRPORouter(state_dim=17, action_dim=len(dataset['catalog']['registry']), hidden_dim=config['hidden_dim'],
            clip_ratio=config['clip_ratio'], kl_coef=config['kl_coef']).to(args.device)
        directory = output/method
        if args.evaluate_only:
            router.load_state_dict(saved['router'])
        else:
            if config.get('initialization') == 'train_static':
                initialize_from_static(router, static_action, margin=config.get('static_prior_margin', .5))
            optimizer = torch.optim.AdamW(router.policy_net.parameters(), lr=config['learning_rate'])
            best, score, stale, history, best_epoch = None, -float('inf'), 0, [], 0
            if config.get('initialization') == 'train_static':
                initial, _ = rollout(router, dataset, dataset['episodes']['validation'], model, normalizer, linear, config,
                    method=method, training=False, seed=seed, enable_probe=not args.disable_probe, quality_fit=quality_fit, resource_fit=resource_fit)
                score, best = float(np.mean([_reward(row, config) for row in initial])), copy.deepcopy(router.state_dict())
                history.append(dict(epoch=0, loss=0., validation_reward=score, elapsed_s=0., **_metrics(initial)))
            for epoch in range(1, config['epochs'] + 1):
                started = time.perf_counter()
                permutation = np.random.default_rng(seed+epoch).permutation(len(dataset['episodes']['train']))[:config['episodes_per_epoch']]
                selected = [dataset['episodes']['train'][int(index)] for index in permutation]
                router.train()
                if config.get('training_feedback') == 'trajectory_return_v1':
                    _, batch = collect_trajectory_groups(router, dataset, selected, model, normalizer, linear, config,
                        method=method, seed=seed+epoch*10000, enable_probe=not args.disable_probe,
                        quality_fit=quality_fit, resource_fit=resource_fit)
                else:
                    _, batch = rollout(router, dataset, selected, model, normalizer, linear, config,
                        method=method, training=True, seed=seed+epoch*10000, enable_probe=not args.disable_probe, quality_fit=quality_fit, resource_fit=resource_fit)
                for _ in range(config['update_epochs']):
                    optimizer.zero_grad(set_to_none=True)
                    losses = router.compute_loss(**batch)
                    if not torch.isfinite(losses['total_loss']):
                        raise FloatingPointError('Nonfinite GRPO loss')
                    losses['total_loss'].backward()
                    torch.nn.utils.clip_grad_norm_(router.policy_net.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                router.eval()
                validation, _ = rollout(router, dataset, dataset['episodes']['validation'], model, normalizer, linear, config,
                    method=method, training=False, seed=seed, enable_probe=not args.disable_probe, quality_fit=quality_fit, resource_fit=resource_fit)
                metrics = _metrics(validation)
                reward = float(np.mean([_reward(row, config) for row in validation]))
                history.append(dict(epoch=epoch, loss=float(losses['total_loss'].detach()), validation_reward=reward,
                    elapsed_s=time.perf_counter()-started,
                    zero_advantage_group_fraction=float(torch.tensor([
                        float(batch['rewards'][batch['group_ids'] == gid].std() < 1e-8)
                        for gid in batch['group_ids'].unique()]).mean()),
                    training_feedback=config.get('training_feedback', 'one_step_counterfactual_v1'),
                    **metrics))
                print(f"{method} epoch={epoch} reward={reward:.4f} quality={metrics['quality_success_rate']:.4f} "
                      f"joint={metrics['joint_satisfaction_rate']:.4f} elapsed_s={history[-1]['elapsed_s']:.1f}", flush=True)
                if reward > score + 1e-5:
                    score, best, best_epoch, stale = reward, copy.deepcopy(router.state_dict()), epoch, 0
                else:
                    stale += 1
                if stale >= config['patience']:
                    break
            router.load_state_dict(best)
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = dict(schema='grpo_causal_replay_v1', router={k: v.cpu() for k, v in best.items()},
                method=method, config=config, seed=seed, best_epoch=best_epoch, dataset_sha256=data_hash,
                world_model_checkpoint_sha256=dataset['metadata']['world_model_checkpoint_sha256'],
                disable_probe=args.disable_probe, candidate_registry=dataset['catalog']['registry'],
                shared_quality_fit=quality_fit, static_anchor_action=static_action, resource_fit=resource_fit)
            torch.save(checkpoint, directory/'best.pt')
            pd.DataFrame(history).to_csv(directory/'training_history.csv', index=False)
        router.eval()
        use_probe = not saved['disable_probe'] if args.evaluate_only else not args.disable_probe
        records, _ = rollout(router, dataset, dataset['episodes']['validation'], model, normalizer, linear, config,
            method=method, training=False, seed=seed, enable_probe=use_probe, quality_fit=quality_fit, resource_fit=resource_fit)
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_parquet(directory/'validation_decisions.parquet', index=False)
        metrics = _metrics(records)
        results[method] = dict(validation=metrics,
            best_epoch=int(saved['best_epoch']) if args.evaluate_only else best_epoch,
            validation_mean_reward=float(np.mean([_reward(row, config) for row in records])),
            per_dataset={name: _metrics([row for row in records if row['dataset'] == name]) for name in sorted({row['dataset'] for row in records})},
            per_load={str(load): _metrics([row for row in records if row['offered_load'] == load]) for load in sorted({row['offered_load'] for row in records})})
        if metrics['dominant_action_fraction'] >= .95:
            warnings.append(f'{method}: at least 95% of actions use one configuration; adaptive scheduling benefit remains unproven.')
        if metrics['probe_rate'] == 0:
            warnings.append(f'{method}: no probes executed; no Stage-2 scheduling benefit can be claimed. See probe_gate_counts.')
        if results[method]['validation_mean_reward'] < static_report['validation_mean_reward']:
            warnings.append(f'{method}: validation reward is below the training-selected static reference.')
    report = dict(mode='frozen_routing_validation' if args.evaluate_only else 'grpo_replay_training',
        weights_updated=not args.evaluate_only, seed=seed, device=args.device, dataset_sha256=data_hash, results=results,
        scoring_protocol=config.get('scoring_protocol', 'legacy_v1'), static_reference=static_report,
        training_feedback=config.get('training_feedback', 'one_step_counterfactual_v1'),
        queue_work_contract=service_contract(dataset['catalog']),
        research_warnings=warnings,
        quality_estimation=('shared training-only per-task request-feature ridge; factorized joint estimate'
                            if quality_fit is not None else 'legacy method-specific quality sources'),
        resource_correction=(resource_fit['audit'] if resource_fit is not None else None),
        horizon=1, scope='fast-routing offline replay; controls are diagnostic baselines, not paper SOTA reproductions',
        provenance=dataset['provenance'])
    output.mkdir(parents=True, exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    inputs = [args.config, args.dataset, _artifact_path(dataset['world_model_checkpoint']),
              _artifact_path(dataset['linear_baseline_anchor'])]
    if args.evaluate_only:
        inputs.append(args.checkpoint)
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p)) for p in inputs],
        outputs=[dict(path=str(p.relative_to(output)), sha256=sha256(p)) for p in output.rglob('*') if p.is_file()]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/routing_autodl.yaml')
    parser.add_argument('--dataset', default='artifacts/routing/replay_v1/routing.pt')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--methods', nargs='+', choices=('world_model', 'linear', 'none'), default=['world_model', 'linear', 'none'])
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--episodes-per-epoch', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--risk-weight', type=float)
    parser.add_argument('--disable-probe', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--checkpoint')
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
