"""AutoDL stage 1: train or freeze-check a topology-bound multi-node RSSM."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from .session import SCHEMA, digest, contract, resolve_nodes, validate_config
from ..routing.train import _ridge_fit, _ridge_predict
from ..routing.service_time import service_contract
from ..world_model.features import RunningNormalizer
from ..world_model.replay import sha256
from ..world_model.rssm import RSSM
from ..world_model.trainer import evaluate_rssm_sequences, train_rssm_sequences


def observation_mask(data):
    mask = torch.zeros(len(data['state_names']), dtype=torch.bool)
    for n in range(len(data['nodes'])):
        mask[torch.tensor([n*17 + i for i in (0, 1, 2, 3, 10)])] = True
    return mask


def validate_dataset(data, config):
    validate_config(config)
    if config.get('source_replay_sha256') and data.get('source_replay_sha256') != config['source_replay_sha256']:
        raise ValueError('Prepared source replay hash does not match the declared experiment')
    if data.get('schema') != SCHEMA or data.get('contract_hash') != digest(data['contract']):
        raise ValueError('Invalid multi-node dataset contract; old single-device checkpoints are incompatible')
    expected = contract(resolve_nodes(data['catalog'], config), data['catalog'], config)
    if expected != data['contract']:
        raise ValueError('Configuration changes the prepared topology/safety contract; prepare a new dataset')
    if (data['state_names'] != expected['state_names'] or data['nodes'] != expected['nodes']
            or data['actions'] != expected['actions']
            or data['queue_work_contract'] != service_contract(data['catalog'])):
        raise ValueError('State/action/service contract mismatch')
    count, dimension = len(data['actions']), len(data['state_names'])
    observed = observation_mask(data)
    for phase in ('train', 'validation'):
        batch = data['batches'][phase]
        if (batch['state'].ndim != 3 or batch['state'].shape[-1] != dimension
                or not torch.isfinite(batch['state']).all()
                or batch['observation'].shape != batch['state'].shape
                or batch['action'].shape != (*batch['state'].shape[:2], count)
                or not ((batch['action'] == 0) | (batch['action'] == 1)).all()
                or not batch['action'].sum(-1).eq(1).all()):
            raise ValueError('Invalid multi-node state/action tensor contract')
        for key, width in (('queue_state', 1), ('resource_state', 3), ('quality', 1),
                           ('latency', 1), ('constraint_violation', 1), ('baseline_latency_s', 1)):
            value = batch[key]
            if value.shape != (*batch['state'].shape[:2], width) or not torch.isfinite(value).all():
                raise ValueError(f'Invalid finite target tensor: {key}')
        masks = batch['state'][..., -count:]
        if not ((masks == 0) | (masks == 1)).all() or not (masks * batch['action']).sum(-1).eq(1).all():
            raise ValueError('Teacher used a forbidden action')
        if not batch['observation'][..., ~observed].eq(0).all():
            raise ValueError('Posterior observations contain unobservable request features')
    if data['safety_audit']['violations'] != 0:
        raise ValueError('Teacher authorization audit failed')


def baseline_features(batch):
    return torch.cat((batch['state'].double(), batch['action'].double(),
                      batch['baseline_latency_s'].double()), -1).reshape(-1,
                      batch['state'].shape[-1] + batch['action'].shape[-1] + 1)


def fit_baselines(data):
    batch = data['batches']['train']
    return dict(linear=_ridge_fit(baseline_features(batch), torch.expm1(batch['latency']).double().reshape(-1, 1), 10.))


def baseline_metrics(data, fitted):
    batch = data['batches']['validation']
    truth = torch.expm1(batch['latency']).cpu()
    linear = _ridge_predict(baseline_features(batch), fitted['linear']).reshape_as(truth)
    quality = torch.zeros_like(batch['quality'])
    chosen = batch['action'].argmax(-1)
    for code, task in ((0, 'gsm8k'), (1, 'mbpp')):
        if task not in data['quality_baseline']:
            continue
        for action, value in enumerate(data['quality_baseline'][task]):
            mask = (batch['state'][..., 6] == code) & (chosen == action)
            quality[..., 0][mask] = value
    return dict(analytic_latency_mae_ms=float((batch['baseline_latency_s'] - truth).abs().mean()*1000),
        train_only_linear_latency_mae_ms=float((linear-truth).abs().mean()*1000),
        training_prevalence_quality_brier=float(((quality-batch['quality'])**2).mean()),
        scope='Forecast controls, not scheduling policies or SOTA baselines')


def run(args):
    started = time.perf_counter()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    for key in ('epochs', 'batch_size', 'hidden_dim', 'latent_dim', 'patience', 'cpu_threads'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('learning_rate', 'beta'):
        if not math.isfinite(config[key]) or config[key] < 0 or (key == 'learning_rate' and config[key] == 0):
            raise ValueError(f'Invalid {key}')
    if args.epochs is not None:
        if args.epochs <= 0:
            raise ValueError('Epoch override must be positive')
        config['epochs'] = args.epochs
    torch.set_num_threads(config['cpu_threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; do not silently fall back to CPU')
    data = torch.load(args.dataset, map_location='cpu', weights_only=True)
    validate_dataset(data, config)
    dataset_hash = sha256(args.dataset)
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory; existing checkpoints are never overwritten')
    mask = observation_mask(data)
    meta = dict(dataset_sha256=dataset_hash, contract_hash=data['contract_hash'],
        state_names=data['state_names'], actions=data['actions'], observation_mask=mask,
        queue_work_contract=data['queue_work_contract'], resource_names=data['resource_names'],
        schema=SCHEMA, provenance=data['provenance'])
    validation = {key: value.to(args.device) for key, value in data['batches']['validation'].items()}
    print(f"Multi-node RSSM: device={args.device}, nodes={len(data['nodes'])}, "
          f"state_dim={len(data['state_names'])}, action_dim={len(data['actions'])}; stage=world_model_only", flush=True)
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen evaluation requires --checkpoint')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        previous = saved.get('metadata', {})
        if (saved.get('training_protocol') != 'recurrent_prior_supervision_v1'
                or previous.get('schema') != SCHEMA or previous.get('dataset_sha256') != dataset_hash
                or previous.get('contract_hash') != data['contract_hash']
                or previous.get('state_names') != data['state_names'] or previous.get('actions') != data['actions']
                or not torch.equal(previous.get('observation_mask', torch.empty(0)), mask)):
            raise ValueError('Checkpoint dataset/topology/authorization contract mismatch')
        fitted = saved['forecast_baselines']
        model = RSSM(**saved['model_config']).to(args.device)
        model.load_state_dict(saved['model'])
        normalizer = RunningNormalizer(model.state_dim)
        normalizer.mean, normalizer.std = saved['normalizer']['mean'], saved['normalizer']['std']
        seed, best_epoch = int(saved['seed']), int(saved['best_epoch'])
    else:
        seed = int(config['seed'])
        torch.manual_seed(seed)
        model = RSSM(state_dim=len(data['state_names']), observation_dim=len(data['state_names']),
            action_dim=len(data['actions']), hidden_dim=config['hidden_dim'], latent_dim=config['latent_dim'], beta=config['beta']).to(args.device)
        normalizer = RunningNormalizer(model.state_dim)
        training = {key: value.to(args.device) for key, value in data['batches']['train'].items()}
        fitted = fit_baselines(data)
        result = train_rssm_sequences(model, training, validation, epochs=config['epochs'],
            batch_size=config['batch_size'], checkpoint_path=output/'best.pt', normalizer=normalizer,
            learning_rate=config['learning_rate'], patience=config['patience'], seed=seed, metadata=meta,
            observation_mask=mask)
        best_epoch = result['best_epoch']
        pd.DataFrame(result['history']).to_csv(output/'training_history.csv', index=False)
        saved = torch.load(output/'best.pt', map_location='cpu', weights_only=True)
        saved['forecast_baselines'] = fitted
        temporary = output/'baseline_bound.tmp'
        torch.save(saved, temporary)
        temporary.replace(output/'best.pt')
    metrics = evaluate_rssm_sequences(model, validation, normalizer, seed=seed, observation_mask=mask)['metrics']
    baseline = baseline_metrics(data, fitted)
    report = dict(mode='multinode_frozen_validation' if args.evaluate_only else 'multinode_world_model_training',
        weights_updated=not args.evaluate_only, metrics=metrics, baseline=baseline,
        best_epoch=best_epoch, dataset_sha256=dataset_hash, contract_hash=data['contract_hash'],
        state_dim=model.state_dim, action_dim=model.action_dim, nodes=len(data['nodes']), device=args.device,
        safety_audit=data['safety_audit'], elapsed_s=time.perf_counter()-started, provenance=data['provenance'],
        assessment=dict(latency_beats_analytic=metrics['latency_mae_ms'] < baseline['analytic_latency_mae_ms'],
            latency_beats_linear=metrics['latency_mae_ms'] < baseline['train_only_linear_latency_mae_ms'],
            quality_beats_prevalence=metrics['quality_brier'] < baseline['training_prevalence_quality_brier']),
        research_warnings=['Stage 1 forecasts only: GRPO not yet trained; no routing improvement claimed.',
            'Privacy labels and node trust are explicit policy simulations, not sensitive-content ground truth.',
            'Shared GPU measurements scaled into logical nodes; not physical heterogeneous edge deployment.'])
    output.mkdir(parents=True, exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    paths = [Path(args.config), Path(args.dataset)] + ([Path(args.checkpoint)] if args.evaluate_only else [])
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p)) for p in paths],
        outputs=[dict(path=p.name, sha256=sha256(p)) for p in output.iterdir() if p.is_file()]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_stage1.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
