"""Train causal arrival models and evaluate independent H=1/H=4 FIFO planners."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from .load_data import DESCRIPTOR_NAMES, forecast_windows, fit_scaling, history_window, observed_request
from .load_model import ArrivalModel, arrival_loss, matched_arrival_width, physical_descriptor_loss
from .planning import plan_dispatch, fit_authorization_prior, current_reward
from .interval_uncertainty import fit_interval_laws, PROTOCOL as INTERVAL_PROTOCOL
from .latency_risk import fit_latency_risk, PROTOCOL as LATENCY_RISK_PROTOCOL
from .predictor import FrozenNodePredictor
from .routing import analytic_forecast, _record, _score, routing_metrics, _predictor_path
from .session import MultiNodeSession
from .train import validate_dataset
from ..world_model.replay import sha256


PROTOCOL = 'multinode_load_planning_v2'
KINDS = ('rssm', 'mlp', 'rssm_reset')


def validate_config(cfg):
    if cfg.get('training_protocol', 'legacy') not in ('legacy', 'physical_reconstruction_v1'):
        raise ValueError('Invalid training_protocol')
    if (type(cfg.get('reconstruction_weight', 1.)) not in (int, float)
            or not math.isfinite(cfg.get('reconstruction_weight', 1.)) or cfg.get('reconstruction_weight', 1.) < 0):
        raise ValueError('Invalid reconstruction_weight')
    for key in ('cpu_threads', 'history', 'hidden', 'latent', 'beam_width', 'epochs', 'batch_size', 'patience'):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if type(cfg.get('horizon')) is not int or not 2 <= cfg['horizon'] <= 4:
        raise ValueError('horizon must include current and one to three future events')
    if type(cfg.get('seed')) is not int or not 0 <= cfg['seed'] < 2**63:
        raise ValueError('Invalid seed')
    for key in ('learning_rate', 'beta'):
        if type(cfg.get(key)) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'Invalid {key}')
    if cfg['learning_rate'] == 0 or type(cfg.get('enable_probe')) is not bool:
        raise ValueError('Invalid learning rate or probe setting')
    if cfg.get('future_authorization', 'trusted_only') not in ('trusted_only', 'training_pattern_prior'):
        raise ValueError('Invalid future_authorization mode')


def _slice(batch, ids, device):
    return {k: v[ids].to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_arrivals(model, batch, cfg, device):
    model.eval()
    predictions, losses = [], []
    for ids in torch.arange(len(batch['history'])).split(cfg['batch_size']):
        b = _slice(batch, ids, device)
        out = model(b['history'], b['history_mask'], steps=cfg['horizon']-1)
        predictions.append(out['predictions'].cpu())
        n = int(b['target_mask'].sum())
        loss = arrival_loss(out, b['targets'], b['target_mask'], model.scaling(), beta=cfg['beta'],
            observed=b['history'], observed_mask=b['history_mask'],
            reconstruction_weight=cfg.get('reconstruction_weight', 1.))
        if model.training_protocol != 'legacy' and n:
            # Reconstruction teaches filtering, but does not select the best forecaster.
            loss = physical_descriptor_loss(out['predictions'][b['target_mask']],
                                            b['targets'][b['target_mask']], model.scaling())
        losses.append((float(loss), n))
    if not sum(n for _, n in losses):
        raise ValueError('No valid future targets in this partition')
    pred = torch.cat(predictions)
    result = dict(selection_loss=sum(value*n for value, n in losses)/sum(n for _, n in losses), per_horizon={})
    for step in range(cfg['horizon']-1):
        valid = batch['target_mask'][:, step]
        if not valid.any():
            result['per_horizon'][str(step+1)] = dict(samples=0)
            continue
        p, y = pred[:, step][valid], batch['targets'][:, step][valid]
        result['per_horizon'][str(step+1)] = dict(samples=int(valid.sum()),
            interarrival_mae_s=float((p[:, 0].expm1()-y[:, 0].expm1()).abs().mean()),
            interarrival_rmse_s=float((p[:, 0].expm1()-y[:, 0].expm1()).square().mean().sqrt()),
            interarrival_bias_s=float((p[:, 0].expm1()-y[:, 0].expm1()).mean()),
            predicted_interval_mean_s=float(p[:, 0].expm1().mean()),
            predicted_interval_std_s=float(p[:, 0].expm1().std(unbiased=False)),
            deadline_mae_s=float((p[:, 4].expm1()-y[:, 4].expm1()).abs().mean()),
            task_brier=float((p[:, 1]-y[:, 1]).square().mean()),
            difficulty_brier=float((p[:, 5:]-y[:, 5:]).square().mean()))
    return result


def fit_arrivals(kind, train, validation, cfg, device, output):
    started = time.perf_counter()
    architecture = dict(kind=kind, history=cfg['history'], hidden=cfg['hidden'], latent=cfg['latent'])
    if cfg.get('training_protocol', 'legacy') != 'legacy':
        architecture['training_protocol'] = cfg['training_protocol']
    if kind == 'mlp':
        architecture['mlp_width'] = matched_arrival_width(history=cfg['history'], hidden=cfg['hidden'], latent=cfg['latent'],
                                                        training_protocol=cfg.get('training_protocol', 'legacy'))
    torch.manual_seed(cfg['seed'])
    model = ArrivalModel(**architecture).to(device)
    model.set_scaling(fit_scaling(train, physical=cfg.get('training_protocol', 'legacy') != 'legacy'))
    initial = evaluate_arrivals(model, validation, cfg, device)
    best_score, best_epoch = initial['selection_loss'], 0
    best = copy.deepcopy(model.state_dict())
    history, stale = [dict(epoch=0, train_loss=None, validation_loss=best_score)], 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=.01)
    generator = torch.Generator().manual_seed(cfg['seed'])
    for epoch in range(1, cfg['epochs']+1):
        model.train()
        losses = []
        for ids in torch.randperm(len(train['history']), generator=generator).split(cfg['batch_size']):
            b = _slice(train, ids, device)
            if not b['target_mask'].any() and model.training_protocol == 'legacy':
                continue
            optimizer.zero_grad(set_to_none=True)
            pred = model(b['history'], b['history_mask'], steps=cfg['horizon']-1)
            loss = arrival_loss(pred, b['targets'], b['target_mask'], model.scaling(), beta=cfg['beta'],
                observed=b['history'], observed_mask=b['history_mask'],
                reconstruction_weight=cfg.get('reconstruction_weight', 1.))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite arrival training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = evaluate_arrivals(model, validation, cfg, device)
        history.append(dict(epoch=epoch, train_loss=sum(losses)/len(losses), validation_loss=metrics['selection_loss']))
        print(f"arrival {kind} epoch={epoch} train_loss={history[-1]['train_loss']:.5f} val_loss={metrics['selection_loss']:.5f}", flush=True)
        if metrics['selection_loss'] < best_score-1e-6:
            best, best_score, best_epoch, stale = copy.deepcopy(model.state_dict()), metrics['selection_loss'], epoch, 0
        else:
            stale += 1
        if stale >= cfg['patience']:
            break
    model.load_state_dict(best)
    model.eval().requires_grad_(False)
    pd.DataFrame(history).to_csv(output/f'{kind}_training_history.csv', index=False)
    return model, dict(architecture=architecture, model={k: v.detach().cpu() for k, v in best.items()},
        best_epoch=best_epoch, elapsed_s=time.perf_counter()-started,
        forecast_metrics=evaluate_arrivals(model, validation, cfg, device))


@torch.no_grad()
def fit_training_interval_laws(model, training, cfg, device, *, mean_future=None):
    if mean_future is not None:
        predictions = mean_future[None, None].expand(len(training['history']), cfg['horizon']-1, -1)
    else:
        model.eval()
        rows = []
        for ids in torch.arange(len(training['history'])).split(cfg['batch_size']):
            batch = _slice(training, ids, device)
            rows.append(model(batch['history'], batch['history_mask'], steps=cfg['horizon']-1)['predictions'].cpu())
        predictions = torch.cat(rows)
    return fit_interval_laws(predictions, training['targets'], training['target_mask'])


@torch.no_grad()
def evaluate_routing(data, predictor_bundle, arrival_model, cfg, *, horizon, analytic=False, mean_future=None,
                     authorization_prior=None, quality_guard=False, interval_laws=None, latency_risk=None):
    rows = []
    for episode_id, episode in enumerate(data['episodes']['validation']):
        session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        predictor = None if analytic else predictor_bundle.fork()
        prefix = []
        while not session.env.done:
            started = time.perf_counter()
            prefix.append(observed_request(session))
            gate = session.begin_decision(enable_probe=cfg['enable_probe'])
            current = analytic_forecast(session, data) if analytic else predictor.predict(session)
            if latency_risk is not None:
                current = latency_risk.apply(current, episode['datasets'][session.env.cursor], session.state()[9])
            future = torch.empty(0, 10)
            if horizon > 1:
                if mean_future is not None:
                    future = mean_future[None].repeat(horizon-1, 1)
                else:
                    history, mask = history_window(torch.stack(prefix), cfg['history'])
                    device = next(arrival_model.parameters()).device
                    future = arrival_model(history[None].to(device), mask[None].to(device), steps=horizon-1)['predictions'][0].cpu()
            plan = plan_dispatch(session, data, current, future, beam_width=cfg['beam_width'],
                                 authorization_prior=authorization_prior, quality_guard=quality_guard,
                                 interval_laws=interval_laws)
            greedy_values = (_score(current, session.state()[9]) if latency_risk is None else
                torch.tensor([current_reward(current, a, float(session.state()[9])) for a in range(len(session.actions))]))
            greedy = int(greedy_values.masked_fill(~session.mask(), -torch.inf).argmax())
            record = _record(session, plan['action'], gate, current, (time.perf_counter()-started)*1000.,
                             episode_id=episode_id, offered_load=episode['offered_load'])
            record.update(planning_horizon=horizon, forecast_changed_action=greedy != plan['action'],
                          planning_values=plan['values'].tolist(),
                          planning_interval_uncertainty=interval_laws is not None,
                          planning_latency_risk=latency_risk is not None,
                          quality_guard_changed_action=plan['unrestricted_action'] != plan['action'])
            if latency_risk is not None:
                record['predicted_deadline_probability'] = float(current['deadline_probability'][plan['action']])
            rows.append(record)
            if predictor is not None:
                predictor.commit(plan['action'], session.feedback())
        session.env.drain()
    report = routing_metrics(rows)
    report['forecast_changed_action_rate'] = sum(r['forecast_changed_action'] for r in rows)/len(rows)
    report['quality_guard_changed_action_rate'] = sum(r['quality_guard_changed_action'] for r in rows)/len(rows)
    if latency_risk is not None:
        report['risk_deadline_brier'] = sum((r['predicted_deadline_probability']-float(r['latency_s']<=r['deadline_s']))**2
                                              for r in rows)/len(rows)
        report['risk_false_feasible_rate'] = sum(r['predicted_deadline_probability']>=.5 and r['latency_s']>r['deadline_s']
                                                for r in rows)/len(rows)
    per_dataset = {task: routing_metrics([r for r in rows if r['dataset'] == task])
                   for task in sorted({r['dataset'] for r in rows})}
    return rows, dict(validation=report, per_dataset=per_dataset)


def _binding(data, data_hash, predictor_hash, cfg):
    return dict(dataset_sha256=data_hash, contract_hash=data['contract_hash'],
        predictor_sha256=predictor_hash, descriptor_names=DESCRIPTOR_NAMES,
        history=cfg['history'], horizon=cfg['horizon'], beam_width=cfg['beam_width'],
        enable_probe=cfg['enable_probe'], future_authorization=cfg.get('future_authorization', 'trusted_only'),
        **({key: cfg.get(key, 1.) for key in ('training_protocol', 'reconstruction_weight')}
           if cfg.get('training_protocol', 'legacy') != 'legacy' else {}),
        rollout='prior_arrival_nonanticipating_authorization_tree_fifo_v2')


def run(args):
    started = time.perf_counter()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.epochs is not None:
        cfg['epochs'] = args.epochs
    validate_config(cfg)
    torch.set_num_threads(cfg['cpu_threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but not available')
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory; previous results are immutable')
    data_hash = sha256(args.dataset)
    if cfg.get('dataset_sha256') and cfg['dataset_sha256'] != data_hash:
        raise ValueError('Prepared dataset hash differs from declared protocol')
    data = torch.load(args.dataset, map_location='cpu', weights_only=True)
    validate_dataset(data, data['config'])
    predictor_path = _predictor_path(cfg['world_model_checkpoint'], args.dataset)
    predictor_hash = sha256(predictor_path)
    predictor = FrozenNodePredictor(data, data_hash, predictor_path, args.device)
    binding = _binding(data, data_hash, predictor_hash, cfg)
    kinds = args.kinds or list(KINDS)
    models, trained = {}, {}
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen evaluation requires a checkpoint')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if saved.get('protocol') != PROTOCOL or saved.get('binding') != binding:
            raise ValueError('Frozen arrival checkpoint binding mismatch')
        if args.epochs is not None or args.kinds is not None:
            raise ValueError('Frozen evaluation cannot override training settings or model kinds')
        algorithm_keys = ('seed', 'history', 'horizon', 'hidden', 'latent', 'beam_width', 'enable_probe',
                          'epochs', 'batch_size', 'learning_rate', 'patience', 'beta', 'future_authorization',
                          'training_protocol', 'reconstruction_weight')
        if any(cfg.get(k) != saved['config'].get(k) for k in algorithm_keys):
            raise ValueError('Frozen config differs from saved training/planning architecture')
        cfg = saved['config']
        validate_config(cfg)
        kinds, trained = list(saved['models']), saved['models']
        for kind, item in trained.items():
            architecture = item['architecture']
            if (kind != architecture['kind'] or kind not in KINDS
                    or any(architecture[k] != cfg[k] for k in ('history', 'hidden', 'latent'))):
                raise ValueError('Invalid model architecture binding')
            model = ArrivalModel(**item['architecture']).to(args.device)
            model.load_state_dict(item['model'], strict=True)
            models[kind] = model.eval().requires_grad_(False)
        mean_future = saved['training_mean_descriptor']
        authorization_prior = saved['authorization_prior']
        checkpoint_hash = sha256(args.checkpoint)
    else:
        train = forecast_windows(data['episodes']['train'], history=cfg['history'], horizon=cfg['horizon']-1)
        val = forecast_windows(data['episodes']['validation'], history=cfg['history'], horizon=cfg['horizon']-1)
        output.mkdir(parents=True, exist_ok=True)
        for kind in kinds:
            models[kind], trained[kind] = fit_arrivals(kind, train, val, cfg, args.device, output)
        mean_future = fit_scaling(train)['mean']
        authorization_prior = (fit_authorization_prior(data)
            if cfg.get('future_authorization', 'trusted_only') == 'training_pattern_prior' else None)
        saved = dict(protocol=PROTOCOL, binding=binding, config=cfg, models=trained,
                     training_mean_descriptor=mean_future, authorization_prior=authorization_prior)
        torch.save(saved, output/'best.pt')
        checkpoint_hash = sha256(output/'best.pt')
    output.mkdir(parents=True, exist_ok=True)
    risk_models = {}
    if args.latency_risk:
        risk_models['analytic'] = fit_latency_risk(data)
        risk_models['shared_current_rssm'] = fit_latency_risk(data, predictor)
    interval_laws = {}
    interval_support = []
    if args.interval_uncertainty:
        if authorization_prior is None:
            raise ValueError('Interval uncertainty requires future_authorization=training_pattern_prior')
        training = forecast_windows(data['episodes']['train'], history=cfg['history'], horizon=cfg['horizon']-1)
        interval_support = training['target_mask'].sum(0).tolist()
        interval_laws['analytic_mean'] = fit_training_interval_laws(None, training, cfg, args.device, mean_future=mean_future)
        for kind, model in models.items():
            interval_laws[kind] = fit_training_interval_laws(model, training, cfg, args.device)
    routing = {}
    cases = [('analytic_h1', None, 1, True, None),
             (f'analytic_mean_h{cfg["horizon"]}', None, cfg['horizon'], True, mean_future)]
    if 'rssm' in models:
        cases.append(('rssm_h1', None, 1, False, None))
    for kind in kinds:
        cases.append((f'{kind}_h{cfg["horizon"]}', models[kind], cfg['horizon'], False, None))
    for name, model, horizon, analytic, mean in cases:
        law = None
        if args.interval_uncertainty and horizon > 1:
            key = 'analytic_mean' if analytic else model.kind
            law = interval_laws[key]
            name = name.replace(f'_h{horizon}', f'_interval_h{horizon}')
        risk_model = None
        if args.latency_risk:
            risk_model = risk_models['analytic' if analytic else 'shared_current_rssm']
            name = name.replace(f'_h{horizon}', f'_risk_h{horizon}')
        use_guard = args.quality_guard and horizon > 1
        if use_guard:
            name = name.replace(f'_h{horizon}', f'_guarded_h{horizon}')
        print(f'Routing frozen development replay: {name}', flush=True)
        rows, routing[name] = evaluate_routing(data, predictor, model, cfg,
            horizon=horizon, analytic=analytic, mean_future=mean, authorization_prior=authorization_prior,
            quality_guard=use_guard, interval_laws=law, latency_risk=risk_model)
        pd.DataFrame(rows).to_parquet(output/f'{name}_decisions.parquet', index=False)
        print(json.dumps(dict(case=name, **{key: routing[name]['validation'][key]
            for key in ('quality_success_rate', 'joint_satisfaction_rate', 'p95_latency_s', 'forecast_changed_action_rate')})), flush=True)
    if sha256(args.dataset) != data_hash or sha256(predictor_path) != predictor_hash:
        raise RuntimeError('Immutable source or predictor changed')
    if args.evaluate_only and sha256(args.checkpoint) != checkpoint_hash:
        raise RuntimeError('Frozen arrival weights changed')
    report = dict(protocol=PROTOCOL, mode='frozen_evaluation' if args.evaluate_only else 'train_then_development_evaluation',
        weights_updated=not args.evaluate_only, predictor_weights_updated=False, binding=binding,
        evaluation_policy=dict(quality_guard=args.quality_guard,
            interval_uncertainty=INTERVAL_PROTOCOL if args.interval_uncertainty else None,
            interval_laws=interval_laws,
            interval_training_targets_per_horizon=interval_support,
            latency_risk=LATENCY_RISK_PROTOCOL if args.latency_risk else None,
            latency_risk_state={key: value.state() for key, value in risk_models.items()},
            guard_protocol=('H1_quality_and_ecdf_joint_preservation_v1' if args.latency_risk else
                'H1_point_quality_and_feasibility_preservation_v1') if args.quality_guard else None),
        parameter_counts={kind: sum(p.numel() for p in model.parameters()) for kind, model in models.items()},
        training={kind: {k: v for k, v in item.items() if k != 'model'} for kind, item in trained.items()},
        routing=routing, elapsed_s=time.perf_counter()-started, device=args.device,
        research_warnings=['Development split reused; this is not an untouched confirmatory test.',
            'Independent arrival forecasting/planning experiment; no new GRPO training or slow orchestration.',
            'Matched MLP/reset controls replace the arrival model only; the current-request predictor is shared frozen RSSM.',
            'Future authorization is a declared prediction assumption, never future caller metadata; future task/service are conditional-mean approximations.',
            'No physical edge/cloud, energy, content-safety or paper SOTA claims.',
            'Measured controller runtime is reported but not charged to simulated queues.'])
    if args.interval_uncertainty:
        report['research_warnings'].append('Interval shapes use in-sample training residuals, not calibrated coverage; '
            'horizon innovations are independent; future task/service/quality remain point approximations; '
            'zero-support horizons use a declared point fallback, not estimated uncertainty.')
    if args.latency_risk:
        report['research_warnings'].append('Current latency ECDF uses in-sample TRAIN task/action residuals; '
            'missing groups use pooled training dispatch residuals. No distribution-free coverage or safety guarantee; '
            'quality times deadline probability assumes conditional independence. Future reward remains point-timing-based.')
    (output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    outputs = sorted(p for p in output.iterdir() if p.is_file())
    inputs = [dict(path=str(args.dataset), sha256=data_hash), dict(path=str(predictor_path), sha256=predictor_hash),
              dict(path=str(args.config), sha256=sha256(args.config))]
    if args.evaluate_only:
        inputs.append(dict(path=str(args.checkpoint), sha256=checkpoint_hash))
    (output/'manifest.json').write_text(json.dumps(dict(protocol=PROTOCOL,
        inputs=inputs,
        checkpoint_sha256=checkpoint_hash, outputs=[dict(path=p.name, sha256=sha256(p)) for p in outputs]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_multistep.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--kinds', nargs='+', choices=KINDS)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--quality-guard', action='store_true',
        help='Explicit H4 planner control: preserve current H1 predicted quality and feasibility; weights unchanged')
    parser.add_argument('--interval-uncertainty', action='store_true',
        help='Explicit evaluation control: training-only mean-preserving two-atom interval chance tree; no weight updates')
    parser.add_argument('--latency-risk', action='store_true',
        help='Explicit evaluation control: current-request deadline probability from TRAIN residual ECDF; no weight updates')
    parser.add_argument('--checkpoint')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2, allow_nan=False))
