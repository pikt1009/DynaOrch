"""Train only a request-conditioned quality branch from existing scored TRAIN pairs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
import yaml

from .predictor import FrozenNodePredictor
from .residual import ResidualForecaster, base_state_digest, base_predictor_digest, REQUEST_QUALITY_PROTOCOL
from .session import digest
from .semantic import validate_semantics, semantic_digest, semantic_rows
from .train import validate_dataset
from ..world_model.replay import sha256


PROTOCOL = REQUEST_QUALITY_PROTOCOL
REQUEST_COLUMNS = (6, 7, 8, 12, 13, 14, 15, 16)


def pack_requests(data):
    if data['actions'][-1]['kind'] != 'reject' or any(a['kind'] != 'dispatch' for a in data['actions'][:-1]):
        raise ValueError('Quality branch requires ordered dispatch actions then reject')
    unique = {}
    for ep in data['episodes']['train']:
        for t, key in enumerate(zip(ep['datasets'], ep['request_ids'])):
            features = ep['context'][t, list(REQUEST_COLUMNS)].float().clone()
            if key[0] not in ('gsm8k', 'mbpp') or features[0] != (0. if key[0]=='gsm8k' else 1.):
                raise ValueError('Quality task name/code mismatch')
            scores = torch.stack([ep['quality'][t, a['registry_index']] for a in data['actions'][:-1]])
            if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError('Every candidate requires a finite measured score; missing is not failure')
            if not torch.isfinite(features).all():
                raise ValueError('Request features must be finite')
            target = (scores >= 1-1e-9).float()
            probe = features.clone()
            available = bool(ep['probe_eligible'][t])
            if available:
                probe[3:] = ep['stage2_probabilities'][t]
            if (not torch.isfinite(probe).all() or (probe[3:] < 0).any()
                    or not torch.isclose(probe[3:].sum(), torch.tensor(1.), atol=1e-5)):
                raise ValueError('Invalid cached probe probability features')
            row = (features, target, probe, torch.tensor(available))
            if key in unique and not all(torch.equal(a, b) for a, b in zip(unique[key], row)):
                raise ValueError('Duplicate TRAIN request has conflicting/inconsistent features or scores')
            unique[key] = row
    keys = sorted(unique)
    if not keys:
        raise ValueError('Request quality training needs nonempty TRAIN requests')
    values = list(zip(*(unique[key] for key in keys)))
    return dict(keys=keys, features=torch.stack(values[0]), targets=torch.stack(values[1]),
                probe_features=torch.stack(values[2]), probe_available=torch.stack(values[3]))


def _attach_semantics(packed, bank, data):
    dimension = validate_semantics(bank, data)
    vectors = semantic_rows(bank, packed['keys'], 'train')
    for key in ('features', 'probe_features'):
        packed[key] = torch.cat((packed[key], vectors), -1)
    return dimension


def pairwise_reference_actions(packed, data):
    if data['actions'][-1]['kind'] != 'reject':
        raise ValueError('Pairwise quality requires a final reject action')
    references = {}
    for task in {key[0] for key in packed['keys']}:
        prior = torch.tensor(data['quality_baseline'][task][:-1])
        if (prior.shape != (packed['targets'].shape[1],) or not torch.isfinite(prior).all()
                or ((prior < 0) | (prior > 1)).any()):
            raise ValueError('Invalid TRAIN reference priors for pairwise quality')
        references[task] = int(prior.argmax())
    return torch.tensor([references[key[0]] for key in packed['keys']], dtype=torch.long)


def pairwise_quality_loss(logits, targets, reference_actions):
    if (logits.shape != targets.shape or reference_actions.shape != (len(logits),)
            or not torch.isfinite(logits).all() or not ((targets == 0) | (targets == 1)).all()
            or ((reference_actions < 0) | (reference_actions >= logits.shape[1])).any()):
        raise ValueError('Invalid pairwise quality training inputs')
    reference_logit = logits.gather(1, reference_actions[:, None])
    reference_target = targets.gather(1, reference_actions[:, None])
    direction = reference_target-targets
    discordant = direction != 0
    losses = F.softplus(-direction*(reference_logit-logits))
    return (losses*discordant).sum(-1)/discordant.sum(-1).clamp_min(1)


def split_requests(keys, seed, fraction):
    if not 0 < fraction < 1:
        raise ValueError('monitor_fraction must be between zero and one')
    fit, monitor = [], []
    for task in sorted({key[0] for key in keys}):
        ids = [i for i, key in enumerate(keys) if key[0] == task]
        if len(ids) < 2:
            raise ValueError('Each task needs two unique TRAIN requests for grouped monitoring')
        ids.sort(key=lambda i: hashlib.sha256(json.dumps([seed, *keys[i]]).encode()).digest())
        n = min(len(ids)-1, max(1, round(len(ids)*fraction)))
        monitor.extend(ids[:n])
        fit.extend(ids[n:])
    return torch.tensor(fit, dtype=torch.long), torch.tensor(monitor, dtype=torch.long)


def _metrics(head, packed, ids):
    with torch.no_grad():
        prediction = head.logits(packed['features'][ids])[:, :-1].sigmoid().cpu()
    truth = packed['targets'][ids].cpu()
    tasks = [packed['keys'][i][0] for i in ids.tolist()]
    per_task = {task: float((prediction[torch.tensor([t==task for t in tasks])]
                            -truth[torch.tensor([t==task for t in tasks])]).square().mean())
                for task in sorted(set(tasks))}
    return dict(brier=float((prediction-truth).square().mean()), per_task_brier=per_task,
                balanced_brier=sum(per_task.values())/len(per_task), requests=len(ids))


def _monitor_metrics(head, packed, ids, pairwise_weight):
    metrics = _metrics(head, packed, ids)
    if pairwise_weight:
        device = next(head.parameters()).device
        with torch.no_grad():
            logits = head.logits(packed['features'][ids].to(device))[:, :-1]
            labels = packed['targets'][ids].to(device)
            references = packed['reference_actions'][ids].to(device)
            discordant = labels.ne(labels.gather(1, references[:, None])).any(-1)
            relative = pairwise_quality_loss(logits, labels, references)
            tasks = sorted({packed['keys'][i][0] for i in ids.tolist()})
            per_task = []
            for task in tasks:
                task_mask = torch.tensor([packed['keys'][i][0] == task for i in ids.tolist()], device=device)
                eligible = task_mask & discordant
                per_task.append(float(relative[eligible].mean()) if eligible.any() else 0.)
            metrics['balanced_pairwise_loss'] = sum(per_task)/len(per_task)
            metrics['selection_score'] = metrics['balanced_brier'] + pairwise_weight*metrics['balanced_pairwise_loss']
    return metrics


def relative_quality_diagnostics(head, packed, ids):
    with torch.no_grad():
        quality = head.logits(packed['features'][ids])[:, :-1].cpu()
    labels = packed['targets'][ids].cpu()
    tasks = [packed['keys'][index][0] for index in ids.tolist()]
    report = {}
    for task in sorted(set(tasks)):
        selected = torch.tensor([name == task for name in tasks])
        values, truth = quality[selected], labels[selected]
        comparisons = {}
        for candidate in range(truth.shape[1]):
            for reference in range(truth.shape[1]):
                if candidate == reference:
                    continue
                allowed = values[:, candidate] >= values[:, reference]
                delta = truth[:, candidate]-truth[:, reference]
                losses = int(((delta < 0) & allowed).sum())
                gains = int(((delta > 0) & allowed).sum())
                comparisons[f'candidate_{candidate}_reference_{reference}'] = dict(
                    requests=len(truth), allowed=int(allowed.sum()), losses=losses, gains=gains,
                    net_correct=gains-losses, all_losses=int((delta < 0).sum()), all_gains=int((delta > 0).sum()))
        report[task] = comparisons
    return report


def _initialize_head(head, packed, ids):
    with torch.no_grad():
        head.input_mean.copy_(packed['features'][ids].mean(0))
        head.input_std.copy_(packed['features'][ids].std(0, unbiased=False).clamp_min(.1))
        pooled = packed['targets'][ids].mean(0).clamp(1e-4, 1-1e-4)
        for code in (0, 1):
            selected = ids[packed['features'][ids, 0].cpu() == code]
            prior = packed['targets'][selected].mean(0).clamp(1e-4, 1-1e-4) if len(selected) else pooled
            head.prior_logits[code, :-1].copy_(torch.logit(prior))


def _fit(head, packed, fit_ids, monitor_ids, config, *, epochs=None):
    _initialize_head(head, packed, fit_ids)
    device = next(head.parameters()).device
    optimizer = torch.optim.AdamW(head.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    generator = torch.Generator().manual_seed(config['seed'])
    pairwise_weight = config.get('pairwise_loss_weight', 0.)

    baseline = _monitor_metrics(head, packed, monitor_ids, pairwise_weight)
    best, best_epoch, best_score, stale = (copy.deepcopy(head.state_dict()), 0,
        baseline.get('selection_score', baseline['balanced_brier']), 0)
    history = [dict(epoch=0, loss=None, **baseline)]
    counts = {task: sum(packed['keys'][i][0] == task for i in fit_ids.tolist())
              for task in sorted({packed['keys'][i][0] for i in fit_ids.tolist()})}
    for epoch in range(1, (config['epochs'] if epochs is None else epochs)+1):
        head.train()
        losses = []
        order = fit_ids[torch.randperm(len(fit_ids), generator=generator)]
        for ids in order.split(config['batch_size']):
            features = packed['features'][ids].to(device)
            truth = packed['targets'][ids].to(device)
            loss0 = F.binary_cross_entropy_with_logits(head.logits(features)[:, :-1], truth, reduction='none').mean(-1)
            loss1 = F.binary_cross_entropy_with_logits(head.logits(packed['probe_features'][ids].to(device))[:, :-1], truth,
                                                      reduction='none').mean(-1)
            available = packed['probe_available'][ids].to(device)
            per_request = torch.where(available, .5*(loss0+loss1), loss0)
            if pairwise_weight:
                references = packed['reference_actions'][ids].to(device)
                relative0 = pairwise_quality_loss(head.logits(features)[:, :-1], truth, references)
                relative1 = pairwise_quality_loss(head.logits(packed['probe_features'][ids].to(device))[:, :-1],
                                                  truth, references)
                per_request = per_request + pairwise_weight*torch.where(available,
                    .5*(relative0+relative1), relative0)
            weights = features.new_tensor([len(fit_ids)/(len(counts)*counts[packed['keys'][i][0]]) for i in ids.tolist()])
            loss = (per_request*weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite quality branch loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        metrics = _monitor_metrics(head, packed, monitor_ids, pairwise_weight)
        history.append(dict(epoch=epoch, loss=sum(losses)/len(losses), **metrics))
        if epochs is not None:
            continue
        score = metrics.get('selection_score', metrics['balanced_brier'])
        if score < best_score-1e-8:
            best, best_score, best_epoch, stale = copy.deepcopy(head.state_dict()), score, epoch, 0
        else:
            stale += 1
        if epoch % 10 == 0:
            print(f"quality epoch={epoch} monitor_brier={metrics['balanced_brier']:.6f}", flush=True)
        if stale >= config['patience']:
            break
    if epochs is None:
        head.load_state_dict(best)
    return best_epoch, history, baseline


def run(args):
    started = time.perf_counter()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if type(config.get('seed')) is not int or not 0 <= config['seed'] < 2**63:
        raise ValueError('seed must be an integer in [0, 2**63)')
    for key in ('epochs', 'patience', 'batch_size', 'hidden_dim', 'cpu_threads'):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f'Invalid {key}')
    for key in ('learning_rate', 'weight_decay', 'monitor_fraction'):
        if type(config.get(key)) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'Invalid {key}')
    if config['learning_rate'] <= 0:
        raise ValueError('learning_rate must be positive')
    pairwise_weight = config.get('pairwise_loss_weight', 0.)
    if type(pairwise_weight) not in (int, float) or not math.isfinite(pairwise_weight) or pairwise_weight < 0:
        raise ValueError('Invalid pairwise_loss_weight')
    torch.set_num_threads(config['cpu_threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Never overwrite an existing quality run')
    data = torch.load(args.dataset, weights_only=True, map_location='cpu')
    validate_dataset(data, data['config'])
    data_hash = sha256(args.dataset)
    packed = pack_requests(data)
    semantic_bank, semantic_dimension, semantic_file_hash = None, 0, None
    fit_ids, monitor_ids = split_requests(packed['keys'], config['seed'], config['monitor_fraction'])
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen evaluation requires --checkpoint')
        saved = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
        FrozenNodePredictor(data, data_hash, args.checkpoint, 'cpu')
        metadata = saved.get('request_quality_training', {})
        if metadata.get('protocol') != PROTOCOL or metadata.get('refitted_on_all_train'):
            raise ValueError('Use selection.pt for unbiased internal-monitor recheck, not refitted best.pt')
        if saved['binding']['dataset_sha256'] != data_hash or metadata['keys_sha256'] != digest(packed['keys']):
            raise ValueError('Frozen quality checkpoint dataset binding mismatch')
        config = metadata['config']
        fit_ids, monitor_ids = split_requests(packed['keys'], config['seed'], config['monitor_fraction'])
        pairwise_weight = config.get('pairwise_loss_weight', 0.)
        semantic_bank = saved.get('request_quality_semantics')
        if semantic_bank is not None:
            semantic_dimension = _attach_semantics(packed, semantic_bank, data)
        if args.semantic_features:
            supplied = torch.load(args.semantic_features, map_location='cpu', weights_only=True)
            validate_semantics(supplied, data)
            if semantic_bank is None or semantic_digest(supplied) != semantic_digest(semantic_bank):
                raise ValueError('Semantic override conflicts with frozen checkpoint inputs')
        if pairwise_weight:
            packed['reference_actions'] = pairwise_reference_actions(packed, data)
        model = ResidualForecaster(**saved['model_config']).to(args.device)
        model.load_state_dict(saved['model'])
        baseline, best_epoch = metadata['baseline'], metadata['best_epoch']
        base_unchanged = metadata['base_state_sha256'] == base_state_digest(saved['model'])
    else:
        if not args.base_checkpoint:
            raise ValueError('Quality-only training requires --base-checkpoint')
        if type(config.get('semantic_features_required', False)) is not bool:
            raise ValueError('semantic_features_required must be boolean')
        if config.get('semantic_features_required', False) and not args.semantic_features:
            raise ValueError('Semantic quality training requires --semantic-features; no fallback to eight features')
        if args.semantic_features:
            semantic_file_hash = sha256(args.semantic_features)
            semantic_bank = torch.load(args.semantic_features, map_location='cpu', weights_only=True)
            semantic_dimension = _attach_semantics(packed, semantic_bank, data)
        bundle = FrozenNodePredictor(data, data_hash, args.base_checkpoint, 'cpu')
        saved = torch.load(args.base_checkpoint, weights_only=True, map_location='cpu')
        if saved['model_config'].get('quality_action_dim', 0):
            raise ValueError('Start from the original predictor, not an already fitted quality branch')
        model_config = dict(saved['model_config'], quality_action_dim=len(data['actions']),
                            quality_hidden_dim=config['hidden_dim'])
        if semantic_dimension:
            model_config['quality_semantic_dim'] = semantic_dimension
            saved['request_quality_semantics'] = semantic_bank
        torch.manual_seed(config['seed'])
        model = ResidualForecaster(**model_config).to(args.device)
        missing, unexpected = model.load_state_dict(saved['model'], strict=False)
        if unexpected or any(not key.startswith('request_quality.') for key in missing):
            raise ValueError('Base model architecture mismatch')
        model.requires_grad_(False)
        model.request_quality.requires_grad_(True)
        if pairwise_weight:
            packed['reference_actions'] = pairwise_reference_actions(packed, data)
        # Metrics operate on CPU tensors; only the tiny head uses the selected device.
        packed = {key: value.to(args.device) if isinstance(value, torch.Tensor) else value for key, value in packed.items()}
        best_epoch, history, baseline = _fit(model.request_quality, packed, fit_ids, monitor_ids, config)
        base_unchanged = all(torch.equal(value.cpu(), model.state_dict()[key].cpu()) for key, value in saved['model'].items())
        if not base_unchanged or sha256(args.base_checkpoint) != bundle.checkpoint_hash:
            raise RuntimeError('Frozen base predictor changed')
        saved = copy.deepcopy(saved)
        saved['model_config'] = model_config
    if args.evaluate_only:
        packed = {key: value.to(args.device) if isinstance(value, torch.Tensor) else value for key, value in packed.items()}
    model.eval()
    monitor = _monitor_metrics(model.request_quality, packed, monitor_ids, pairwise_weight)
    relative_monitor = relative_quality_diagnostics(model.request_quality, packed, monitor_ids)
    metadata = dict(protocol=PROTOCOL, config=config, keys_sha256=digest(packed['keys']),
        base_state_sha256=base_state_digest(model.state_dict()),
        base_predictor_sha256=base_predictor_digest(dict(saved, model=model.state_dict())),
        best_epoch=best_epoch, baseline=baseline, monitor=monitor, relative_monitor=relative_monitor, fit_requests=len(fit_ids),
        monitor_requests=len(monitor_ids), base_weights_unchanged=base_unchanged, refitted_on_all_train=False)
    if pairwise_weight:
        metadata['pairwise_loss_weight'] = float(pairwise_weight)
    if semantic_bank is not None:
        metadata['semantic_sha256'] = semantic_digest(semantic_bank)
    report = dict(protocol=PROTOCOL, weights_updated=not args.evaluate_only, base_weights_unchanged=base_unchanged,
        best_epoch=best_epoch, baseline=baseline, monitor=monitor, relative_monitor=relative_monitor, fit_requests=len(fit_ids),
        monitor_requests=len(monitor_ids), unique_train_requests=len(packed['keys']),
        cached_candidate_pairs=packed['targets'].numel(), pairwise_loss_weight=float(pairwise_weight),
        semantic_dim=semantic_dimension, semantic_sha256=metadata.get('semantic_sha256'),
        elapsed_s=time.perf_counter()-started, device=args.device,
        monitor_improved=best_epoch>0, caveats=[
            'TRAIN internal monitor only; frozen upstream difficulty extractor may have seen all TRAIN requests.',
            'No validation/test selection or routing superiority claim. Probe views share one request weight.',
            'best.pt refits on all TRAIN using the monitor-selected epoch count; selection.pt preserves monitor evidence.'])
    output.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_only:
        saved['model'] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        saved['request_quality_training'] = metadata
        torch.save(saved, output/'selection.pt')
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        # Refit only the quality head, using a preselected fixed budget and no monitor selection.
        torch.manual_seed(config['seed'])
        fresh = ResidualForecaster(**saved['model_config']).to(args.device)
        fresh.load_state_dict(torch.load(args.base_checkpoint, weights_only=True, map_location='cpu')['model'], strict=False)
        fresh.requires_grad_(False)
        fresh.request_quality.requires_grad_(True)
        all_ids = torch.arange(len(packed['keys']))
        _fit(fresh.request_quality, packed, all_ids, all_ids, config, epochs=best_epoch)
        saved['model'] = {key: value.detach().cpu().clone() for key, value in fresh.state_dict().items()}
        saved['request_quality_training'] = dict(metadata, refitted_on_all_train=True)
        torch.save(saved, output/'best.pt')
    if sha256(args.dataset) != data_hash:
        raise RuntimeError('Replay changed during quality fitting')
    if not args.evaluate_only and sha256(args.base_checkpoint) != bundle.checkpoint_hash:
        raise RuntimeError('Original predictor changed during final refit')
    if semantic_file_hash is not None and sha256(args.semantic_features) != semantic_file_hash:
        raise RuntimeError('Semantic source features changed during quality fitting')
    report['elapsed_s'] = time.perf_counter()-started
    (output/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    inputs = [Path(args.dataset), Path(args.config), Path(args.checkpoint if args.evaluate_only else args.base_checkpoint)]
    if args.semantic_features:
        inputs.append(Path(args.semantic_features))
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p)) for p in inputs]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_request_quality.yaml')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--base-checkpoint')
    parser.add_argument('--semantic-features')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
