"""Anchored multi-node forecasts: causal RSSM and matched-input MLP control.

This is a separate, versioned training protocol. It does not alter legacy RSSM
checkpoints or the prepared teacher trajectories, and makes no routing claims.
"""
from __future__ import annotations

import argparse
import copy
import json
import hashlib
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .train import validate_dataset, observation_mask, fit_baselines, baseline_metrics
from ..world_model.replay import sha256


PROTOCOL = 'multinode_anchored_residual_v2'
REQUEST_QUALITY_PROTOCOL = 'deduplicated_train_request_quality_v1'


def base_state_digest(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if name.startswith('request_quality.'):
            continue
        tensor = tensor.detach().cpu().contiguous()
        value.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        value.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def base_predictor_digest(saved):
    config = {key: value for key, value in saved['model_config'].items()
              if key not in ('quality_action_dim', 'quality_hidden_dim', 'quality_semantic_dim')}
    payload = [base_state_digest(saved['model']), base_state_digest(saved['normalization']), config]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def inference_batch(state, action, baseline_s, quality_prior, nodes):
    """Shared online/offline inputs; never accepts outcome supervision."""
    if (state.ndim not in (2, 3) or action.shape[:-1] != state.shape[:-1]
            or baseline_s.shape != (*state.shape[:-1], 1)
            or quality_prior.shape != baseline_s.shape or not nodes
            or state.shape[-1] != len(nodes)*17+3+action.shape[-1]):
        raise ValueError('Inference feature shape/contract mismatch')
    if not all(torch.isfinite(x).all() for x in (state, action, baseline_s, quality_prior)):
        raise ValueError('Inference features must be finite')
    if ((baseline_s < 0).any() or ((quality_prior < 0) | (quality_prior > 1)).any()
            or not ((action == 0) | (action == 1)).all() or not action.sum(-1).eq(1).all()):
        raise ValueError('Invalid inference baseline, prior or action')
    features = torch.cat((state, action, torch.log1p(baseline_s),
                          torch.logit(quality_prior.clamp(1e-4, 1-1e-4))), -1)
    count = len(nodes)
    queue = torch.log1p(sum(state[..., n*17:n*17+1] for n in range(count)))
    memory = sum(state[..., n*17+3:n*17+4]*nodes[n]['memory_budget_mb'] for n in range(count))
    memory = memory/sum(n['memory_budget_mb'] for n in nodes)
    resource = torch.cat((sum(state[..., n*17+2:n*17+3] for n in range(count))/count,
        memory, torch.log1p(sum(state[..., n*17+1:n*17+2] for n in range(count)))), -1)
    if not torch.isfinite(queue).all() or not torch.isfinite(resource).all():
        raise ValueError('Invalid resource anchors')
    return dict(features=features, baseline_s=baseline_s, quality_prior=quality_prior,
        reject=action[..., -1:].bool(), deadline_s=state[..., 9:10],
        queue_anchor=queue, resource_anchor=resource)


def _normalized(value, key, normalization):
    if normalization is None:
        return value
    mean, std = (normalization[key+s].to(value) for s in ('_mean', '_std'))
    return ((value-mean)/std).clamp(-10., 10.)


def pack_batch(data, phase):
    batch = data['batches'][phase]
    state, action = batch['state'], batch['action']
    if state.ndim != 3 or min(state.shape[:2]) == 0:
        raise ValueError('Forecast target sequences must be nonempty')
    for key, width in (('quality', 1), ('latency', 1), ('constraint_violation', 1),
                       ('queue_state', 1), ('resource_state', 3)):
        value = batch[key]
        if value.shape != (*state.shape[:2], width) or not torch.isfinite(value).all():
            raise ValueError(f'Invalid finite target: {key}')
    for key in ('quality', 'constraint_violation'):
        if not ((batch[key] == 0) | (batch[key] == 1)).all():
            raise ValueError(f'{key} targets must be binary strict-success labels')
    latency_s = torch.expm1(batch['latency'])
    if not torch.isfinite(latency_s).all() or (latency_s < 0).any():
        raise ValueError('Latency target must transform to finite nonnegative seconds')
    codes = set(state[..., 6].unique().tolist())
    if not codes.issubset({0., 1.}):
        raise ValueError('Unknown task code has no training quality prior')
    chosen = action.argmax(-1)
    quality = torch.zeros_like(batch['quality'])
    for code, task in ((0, 'gsm8k'), (1, 'mbpp')):
        values = data['quality_baseline'].get(task)
        if code in codes and values is None:
            raise ValueError(f'Missing training quality prior for {task}')
        if values is not None:
            lookup = state.new_tensor(values)
            if lookup.shape != (action.shape[-1],) or not torch.isfinite(lookup).all() or ((lookup < 0) | (lookup > 1)).any():
                raise ValueError('Invalid training quality prior')
            quality[..., 0] = torch.where(state[..., 6] == code, lookup[chosen], quality[..., 0])
    # Neither features nor anchors read current answer quality or measured duration.
    baseline = batch['baseline_latency_s']
    if not torch.isfinite(baseline).all() or (baseline < 0).any():
        raise ValueError('Baseline latency must be finite and nonnegative')
    packed = inference_batch(state, action, baseline, quality, data['nodes'])
    telemetry = batch['observation'][..., observation_mask(data)]
    if not torch.isfinite(telemetry).all():
        raise ValueError('Forecast features and feedback must be finite')
    return dict(packed, feedback=telemetry, latency_s=latency_s,
        quality=batch['quality'], queue_state=batch['queue_state'], resource_state=batch['resource_state'],
        constraint_violation=batch['constraint_violation'])


def fit_normalization(batch):
    result = {}
    for key in ('features', 'feedback'):
        flat = batch[key].flatten(0, 1)
        result[key+'_mean'] = flat.mean(0).cpu()
        result[key+'_std'] = flat.std(0, unbiased=False).clamp_min(.1).cpu()
    return result


class RequestQualityHead(nn.Module):
    """Candidate-conditioned quality without queue, history or timing inputs."""
    def __init__(self, action_dim, hidden_dim, semantic_dim=0):
        super().__init__()
        self.action_dim, self.semantic_dim = action_dim, semantic_dim
        self.net = nn.Sequential(nn.Linear(8+semantic_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, action_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('input_mean', torch.zeros(8+semantic_dim))
        self.register_buffer('input_std', torch.ones(8+semantic_dim))
        self.register_buffer('prior_logits', torch.zeros(2, action_dim))

    def logits(self, request):
        if (request.shape[-1] != 8+self.semantic_dim or not torch.isfinite(request).all()
                or not torch.isfinite(self.input_mean).all() or not torch.isfinite(self.input_std).all()
                or (self.input_std <= 0).any() or not torch.isfinite(self.prior_logits).all()
                or not ((request[..., 0] == 0) | (request[..., 0] == 1)).all()):
            raise ValueError('Invalid request quality features/normalization')
        return self.net(((request-self.input_mean)/self.input_std).clamp(-10., 10.))+self.prior_logits[request[..., 0].long()]

    def forward(self, features, semantics=None):
        request = torch.cat((features[..., 6:9], features[..., 12:17]), -1)
        if self.semantic_dim:
            if semantics is None or semantics.shape != (*request.shape[:-1], self.semantic_dim):
                raise ValueError('Semantic quality branch requires aligned prompt embeddings')
            request = torch.cat((request, semantics), -1)
        probabilities = self.logits(request).sigmoid()
        state_dim = features.shape[-1]-self.action_dim-2
        action = features[..., state_dim:state_dim+self.action_dim]
        return (probabilities*action).sum(-1, keepdim=True)


class ResidualForecaster(nn.Module):
    def __init__(self, feature_dim, feedback_dim, *, kind='rssm', hidden_dim=64,
                 latent_dim=16, residual_scale_s=5., history_mode='carry',
                 quality_action_dim=0, quality_hidden_dim=32, quality_semantic_dim=0):
        super().__init__()
        if kind not in ('rssm', 'mlp') or residual_scale_s <= 0 or history_mode not in ('carry', 'reset'):
            raise ValueError('Invalid residual model kind or scale')
        self.kind, self.hidden_dim, self.latent_dim = kind, hidden_dim, latent_dim
        self.history_mode = history_mode
        self.scale = float(residual_scale_s)
        if kind == 'rssm':
            self.transition = nn.GRUCell(feature_dim + latent_dim, hidden_dim)
            self.prior = nn.Linear(hidden_dim, latent_dim*2)
            self.posterior = nn.Linear(hidden_dim + feedback_dim, latent_dim*2)
        width = feature_dim + (hidden_dim + latent_dim if kind == 'rssm' else 0)
        self.head = nn.Sequential(nn.Linear(width, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 7))
        # A new model starts at the declared baselines, not at random predictions.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if (type(quality_action_dim) is not int or quality_action_dim < 0
                or type(quality_hidden_dim) is not int or quality_hidden_dim < 1
                or type(quality_semantic_dim) is not int or quality_semantic_dim < 0
                or (quality_semantic_dim and not quality_action_dim)):
            raise ValueError('Invalid request quality branch dimensions')
        self.request_quality = (RequestQualityHead(quality_action_dim, quality_hidden_dim, quality_semantic_dim)
                                if quality_action_dim else None)

    def forward(self, batch, normalization=None, *, sample_posterior=False, latency_only=False):
        x, feedback = batch['features'], batch['feedback']
        x, feedback = _normalized(x, 'features', normalization), _normalized(feedback, 'feedback', normalization)
        kl = x.new_zeros(())
        if self.kind == 'mlp':
            raw = self.head(x)
        else:
            h, z = x.new_zeros(len(x), self.hidden_dim), x.new_zeros(len(x), self.latent_dim)
            rows = []
            for t in range(x.shape[1]):
                if self.history_mode == 'reset':
                    h, z = torch.zeros_like(h), torch.zeros_like(z)
                h = self.transition(torch.cat((x[:, t], z), -1), h)
                pm, ps = self.prior(h).chunk(2, -1)
                ps = F.softplus(ps) + 1e-4
                # Forecast using prior mean BEFORE assimilating current feedback.
                rows.append(self.head(torch.cat((x[:, t], h, pm), -1)))
                qm, qs = self.posterior(torch.cat((h, feedback[:, t]), -1)).chunk(2, -1)
                qs = F.softplus(qs) + 1e-4
                kl = kl + (torch.log(ps/qs) + (qs.square()+(qm-pm).square())/(2*ps.square())-.5).sum(-1).mean()
                z = qm + qs*torch.randn_like(qm) if sample_posterior else qm
            raw = torch.stack(rows, 1)
            kl = kl / x.shape[1]
        return dict(self.decode(raw, batch, latency_only=latency_only), kl=kl)

    def decode(self, raw, batch, *, latency_only=False):
        latency = (batch['baseline_s'] + self.scale*raw[..., :1]).clamp_min(0.)
        quality_logit = torch.logit(batch['quality_prior'].clamp(1e-4, 1-1e-4))
        quality = (batch['quality_prior'] + (torch.sigmoid(quality_logit+raw[..., 1:2])
                                            - torch.sigmoid(quality_logit))).clamp(0., 1.)
        if self.request_quality is not None and not latency_only:
            quality = self.request_quality(batch['features'], batch.get('request_semantics'))
        constraint_base = (1-batch['quality_prior'] * torch.sigmoid(batch['deadline_s']-batch['baseline_s'])).clamp(1e-4, 1-1e-4)
        return dict(latency_s=torch.where(batch['reject'], batch['baseline_s'], latency),
            quality_prob=torch.where(batch['reject'], 0., quality),
            queue_state=batch['queue_anchor']+raw[..., 2:3],
            resource_state=batch['resource_anchor']+raw[..., 3:6],
            constraint_prob=torch.where(batch['reject'], 1., torch.sigmoid(torch.logit(constraint_base)+raw[..., 6:7])))

    def prior_step(self, batch, normalization, h, z):
        x = _normalized(batch['features'], 'features', normalization)
        if self.kind == 'mlp':
            raw = self.head(x)
            next_h, mean, std = torch.zeros_like(h), torch.zeros_like(z), torch.ones_like(z)
        else:
            if self.history_mode == 'reset':
                h, z = torch.zeros_like(h), torch.zeros_like(z)
            next_h = self.transition(torch.cat((x, z), -1), h)
            mean, std = self.prior(next_h).chunk(2, -1)
            std = F.softplus(std)+1e-4
            raw = self.head(torch.cat((x, next_h, mean), -1))
        return dict(h=next_h, mean=mean, std=std, predictions=self.decode(raw, batch))

    def posterior_step(self, h, feedback, normalization, *, sample=False):
        if self.kind == 'mlp':
            mean = h.new_zeros(len(h), self.latent_dim)
            std = torch.ones_like(mean)
        else:
            observed = _normalized(feedback, 'feedback', normalization)
            mean, std = self.posterior(torch.cat((h, observed), -1)).chunk(2, -1)
            std = F.softplus(std)+1e-4
        return dict(mean=mean, std=std, z=mean+std*torch.randn_like(mean) if sample else mean)


def matched_mlp_width(feature_dim, feedback_dim, *, hidden_dim, latent_dim):
    reference = ResidualForecaster(feature_dim, feedback_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
    parameters = sum(p.numel() for p in reference.parameters())
    # Single-hidden-layer MLP has (feature_dim + 8)*width + 7 parameters.
    return max(1, round((parameters-7)/(feature_dim+8)))


def forecast_loss(pred, batch, config):
    # Absolute seconds match the reported objective and retain long-tail gradients.
    latency = F.l1_loss(pred['latency_s'], batch['latency_s']) / config['residual_scale_s']
    quality = F.mse_loss(pred['quality_prob'], batch['quality'])
    auxiliary = (F.mse_loss(pred['queue_state'], batch['queue_state'])
        + F.mse_loss(pred['resource_state'], batch['resource_state'])
        + F.mse_loss(pred['constraint_prob'], batch['constraint_violation']))
    return latency + quality + config['auxiliary_weight']*auxiliary + config['beta']*pred['kl']


def evaluate(model, batch, normalization, config, *, predictions=False):
    model.eval()
    with torch.no_grad():
        pred = model(batch, normalization)
    error = pred['latency_s'] - batch['latency_s']
    quality = float(F.mse_loss(pred['quality_prob'], batch['quality']))
    mae = float(error.abs().mean())
    metrics = dict(latency_mae_ms=mae*1000., latency_bias_ms=float(error.mean())*1000.,
        latency_p95_absolute_error_ms=float(torch.quantile(error.abs(), .95))*1000.,
        quality_brier=quality,
        quality_binary_accuracy=float(((pred['quality_prob']>=.5)==batch['quality']).float().mean()),
        constraint_brier=float(F.mse_loss(pred['constraint_prob'], batch['constraint_violation'])),
        queue_log_mae=float((pred['queue_state']-batch['queue_state']).abs().mean()),
        memory_fraction_mae=float((pred['resource_state'][..., 1]-batch['resource_state'][..., 1]).abs().mean()),
        deadline_false_feasible_rate=float(((pred['latency_s']<=batch['deadline_s'])
            & (batch['latency_s']>batch['deadline_s'])).float().mean()),
        selection_score=mae/config['residual_scale_s']+quality)
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError('Nonfinite residual validation metrics')
    return (metrics, pred) if predictions else metrics


def fit(model, training, validation, normalization, config):
    initial = evaluate(model, validation, normalization, config)
    best, best_score, best_epoch = copy.deepcopy(model.state_dict()), initial['selection_score'], 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=.01)
    generator = torch.Generator().manual_seed(int(config['training_seed']))
    history, stale = [dict(epoch=0, train_loss=None, **initial)], 0
    for epoch in range(1, config['epochs']+1):
        model.train()
        losses = []
        for indices in torch.randperm(len(training['features']), generator=generator).split(config['batch_size']):
            batch = {k: v[indices.to(v.device)] for k, v in training.items()}
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch, normalization, sample_posterior=True)
            loss = forecast_loss(pred, batch, config)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite residual training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = evaluate(model, validation, normalization, config)
        history.append(dict(epoch=epoch, train_loss=sum(losses)/len(losses), **metrics))
        print(f"{model.kind} epoch={epoch} mae_ms={metrics['latency_mae_ms']:.1f} "
              f"brier={metrics['quality_brier']:.5f} score={metrics['selection_score']:.5f}", flush=True)
        if metrics['selection_score'] < best_score-1e-6:
            best, best_score, best_epoch, stale = copy.deepcopy(model.state_dict()), metrics['selection_score'], epoch, 0
        else:
            stale += 1
        if stale >= config['patience']:
            break
    model.load_state_dict(best)
    return best_epoch, history, initial


def run(args):
    started = time.perf_counter()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    for key, default in (('residual_scale_s', 5.), ('auxiliary_weight', .05), ('forecast_kind', 'rssm')):
        config.setdefault(key, default)
    config['training_seed'] = args.training_seed if args.training_seed is not None else config.get('training_seed', config['seed'])
    config['history_mode'] = args.history_mode or config.get('history_mode', 'carry')
    config['capacity_match_mlp'] = args.capacity_match_mlp or config.get('capacity_match_mlp', False)
    for key in ('epochs', 'batch_size', 'hidden_dim', 'latent_dim', 'patience', 'cpu_threads'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('residual_scale_s', 'learning_rate', 'auxiliary_weight', 'beta'):
        if not math.isfinite(config[key]) or config[key] < 0 or (key in ('residual_scale_s', 'learning_rate') and config[key] == 0):
            raise ValueError(f'Invalid {key}')
    if args.forecast_kind:
        config['forecast_kind'] = args.forecast_kind
    if args.epochs is not None:
        if args.epochs <= 0:
            raise ValueError('epochs must be positive')
        config['epochs'] = args.epochs
    torch.set_num_threads(config['cpu_threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory; existing results are never overwritten')
    data = torch.load(args.dataset, map_location='cpu', weights_only=True)
    validate_dataset(data, config)
    binding = dict(dataset_sha256=sha256(args.dataset), contract_hash=data['contract_hash'],
        state_names=data['state_names'], actions=data['actions'],
        quality_anchor='unique_training_task_candidate_prevalence',
        prediction_protocol='prior_mean_then_assimilate_telemetry_v1')
    train, val = pack_batch(data, 'train'), pack_batch(data, 'validation')
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen evaluation requires --checkpoint')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if saved.get('protocol') != PROTOCOL or saved.get('binding') != binding:
            raise ValueError('Frozen checkpoint hash/topology contract mismatch')
        if (saved['model_config']['kind'] != config['forecast_kind']
                or saved['model_config']['history_mode'] != config['history_mode']):
            raise ValueError('Frozen model kind/config mismatch')
        if config['capacity_match_mlp'] and not saved['config'].get('capacity_match_mlp', False):
            raise ValueError('Frozen checkpoint is not the requested capacity-matched MLP')
        if saved['model_config']['kind'] == 'mlp' and saved['config'].get('capacity_match_mlp', False):
            expected_width = matched_mlp_width(train['features'].shape[-1], train['feedback'].shape[-1],
                hidden_dim=saved['config']['hidden_dim'], latent_dim=saved['config']['latent_dim'])
            if saved['model_config']['hidden_dim'] != expected_width:
                raise ValueError('Frozen capacity-matched MLP width mismatch')
        normalization, model_config = saved['normalization'], saved['model_config']
        fitted, best_epoch = saved['forecast_baselines'], saved['best_epoch']
        initial, config = saved['initial_metrics'], saved['config']
        config.setdefault('training_seed', config['seed'])
    else:
        normalization = fit_normalization(train)
        hidden_dim = config['hidden_dim']
        if config['forecast_kind'] == 'mlp' and config['capacity_match_mlp']:
            hidden_dim = matched_mlp_width(train['features'].shape[-1], train['feedback'].shape[-1],
                hidden_dim=hidden_dim, latent_dim=config['latent_dim'])
        model_config = dict(feature_dim=train['features'].shape[-1], feedback_dim=train['feedback'].shape[-1],
            kind=config['forecast_kind'], hidden_dim=hidden_dim, latent_dim=config['latent_dim'],
            residual_scale_s=config['residual_scale_s'], history_mode=config['history_mode'])
        fitted = fit_baselines(data)
    torch.manual_seed(int(config['training_seed']))
    model = ResidualForecaster(**model_config).to(args.device)
    train = {k: v.to(args.device) for k, v in train.items()}
    val = {k: v.to(args.device) for k, v in val.items()}
    if args.evaluate_only:
        model.load_state_dict(saved['model'])
    else:
        best_epoch, history, initial = fit(model, train, val, normalization, config)
        saved = dict(protocol=PROTOCOL, binding=binding, model_config=model_config,
            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            normalization=normalization, forecast_baselines=fitted, best_epoch=best_epoch,
            initial_metrics=initial, config=config)
    metrics, predictions = evaluate(model, val, normalization, config, predictions=True)
    baseline = baseline_metrics(data, fitted)
    analytic_error = val['baseline_s'] - val['latency_s']
    baseline.update(analytic_latency_p95_absolute_error_ms=float(torch.quantile(analytic_error.abs(), .95))*1000.,
        analytic_deadline_false_feasible_rate=float(((val['baseline_s']<=val['deadline_s'])
            & (val['latency_s']>val['deadline_s'])).float().mean()))
    warnings = ['Development validation only; no independent test or learned routing benefit claimed.',
        'Logical nodes and synthetic privacy policy; not physical deployment or content-safety evaluation.']
    if best_epoch == 0:
        warnings.append('No validation improvement: zero-residual baseline retained; do not claim learned benefit.')
    if metrics['deadline_false_feasible_rate'] > baseline['analytic_deadline_false_feasible_rate']:
        warnings.append('Deadline false-feasible rate is worse than analytic; lower MAE does not imply safer routing.')
    if metrics['latency_p95_absolute_error_ms'] > baseline['analytic_latency_p95_absolute_error_ms']:
        warnings.append('P95 absolute latency error is worse than analytic; tail improvement is not established.')
    report = dict(mode='anchored_residual_frozen' if args.evaluate_only else 'anchored_residual_training',
        protocol=PROTOCOL, weights_updated=not args.evaluate_only, forecast_kind=model.kind,
        history_mode=model.history_mode, capacity_match_mlp=config['capacity_match_mlp'],
        training_seed=config['training_seed'],
        best_epoch=best_epoch, metrics=metrics, initial_metrics=initial, baseline=baseline,
        parameter_count=sum(p.numel() for p in model.parameters()), binding=binding,
        device=args.device, elapsed_s=time.perf_counter()-started,
        assessment=dict(latency_beats_analytic=metrics['latency_mae_ms'] < baseline['analytic_latency_mae_ms'],
            latency_beats_linear=metrics['latency_mae_ms'] < baseline['train_only_linear_latency_mae_ms'],
            quality_beats_prevalence=metrics['quality_brier'] < baseline['training_prevalence_quality_brier']),
        safety_audit=data['safety_audit'], provenance=data['provenance'], research_warnings=warnings)
    if sha256(args.dataset) != binding['dataset_sha256']:
        raise RuntimeError('Input dataset changed during training')
    output.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_only:
        torch.save(saved, output/'best.tmp')
        (output/'best.tmp').replace(output/'best.pt')
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
    flat = pd.DataFrame({k: predictions[k].detach().cpu().flatten().numpy()
        for k in ('latency_s', 'quality_prob', 'constraint_prob')})
    flat['truth_latency_s'] = val['latency_s'].cpu().flatten().numpy()
    flat['truth_quality'] = val['quality'].cpu().flatten().numpy()
    flat.to_parquet(output/'validation_predictions.parquet', index=False)
    (output/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    inputs = [Path(args.config), Path(args.dataset)] + ([Path(args.checkpoint)] if args.evaluate_only else [])
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p)) for p in inputs],
        outputs=[dict(path=p.name, sha256=sha256(p)) for p in output.iterdir() if p.is_file()]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_residual.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--forecast-kind', choices=['rssm', 'mlp'])
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--training-seed', type=int, help='Optimizer seed only; never changes privacy/topology seed')
    parser.add_argument('--history-mode', choices=['carry', 'reset'], help='Reset is a same-capacity memory ablation')
    parser.add_argument('--capacity-match-mlp', action='store_true', help='Match MLP parameter count to the configured RSSM')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
