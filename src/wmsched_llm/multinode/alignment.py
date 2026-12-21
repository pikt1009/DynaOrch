"""Opt-in, grouped TRAIN-only alignment of an existing cross-fit quality head.

This is a conditional development experiment, not a new blind test protocol.
The original forecaster, risk distributions and normalizer remain frozen.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import quality_budget, routing
from .heldout_policy import restore_policy
from .residual import RequestQualityHead
from .latency_risk import LatencyRisk
from .service_quality import QualityConstraint, fit_quality_reference
from .session import MultiNodeSession, digest
from ..routing.grpo import GRPORouter
from ..world_model.features import RunningNormalizer


PROTOCOL = 'crossfit_quality_teacher_actor_alignment_v1'
PINS = {
    'dataset': ('artifacts/multinode/stage1_v1/replay.pt',
        'd12f7b85b4b12c103ad4a741cdadc26939fc9843a12dd5f81037cf1a7ca56f95'),
    'predictor': ('artifacts/multinode/request_quality_semantic_frozen_20261022/best.pt',
        'b9deaa234707c3ab3f6cf3aa6d446654d2193ac8eff628b438dc6f2dae73d41f'),
    'policy': ('analysis/frozen_quality_diagnosis_20261026/inputs_original/rssm_policy.pt',
        '401dc65cb894f92036cbc278768cf81c55886650dd635e30697731bf089c44d4'),
    'heads': ('analysis/relative_quality_calibration_20261026_v1/development_run_03/crossfit_bundle.pt',
        '3dd032284f02e00e5dda084ee777f9bc35a7bbc62179c58d4a1132706ac36e77'),
}
CONTROL = ('analysis/relative_quality_calibration_20261026_v1/development_run_03/identity_trace.parquet',
    '040e172339a897b2a42b6da07fd9e0cbcdf5ec9fb0dc61a3a002f8f8ed7101b2')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def filter_episode(episode, keys):
    count = len(episode['request_ids'])
    positions = [i for i, key in enumerate(zip(episode['datasets'], episode['request_ids'])) if key in keys]
    result = {}
    for name, value in episode.items():
        if name == 'arrivals':
            result[name] = torch.cat((value[positions], value[-1:]))
        elif isinstance(value, torch.Tensor) and value.ndim and len(value) == count:
            result[name] = value[positions].clone()
        elif isinstance(value, list) and len(value) == count:
            result[name] = [copy.deepcopy(value[i]) for i in positions]
        else:
            result[name] = copy.deepcopy(value)
    return result, positions


def training_view(data, training_keys, excluded_keys):
    training_keys, excluded_keys = set(training_keys), set(excluded_keys)
    if not training_keys or training_keys & excluded_keys:
        raise ValueError('Empty TRAIN or TRAIN/excluded overlap')
    episodes, found = [], set()
    for original in data['episodes']['train']:
        episode, positions = filter_episode(original, training_keys)
        if positions:
            episodes.append(episode)
            found.update(zip(episode['datasets'], episode['request_ids']))
    if found != training_keys:
        raise ValueError('Unknown or missing TRAIN request keys')
    # Do not carry validation episodes or historical trajectory batches into fitting.
    result = {k: v for k, v in data.items() if k not in ('episodes', 'batches')}
    result['episodes'] = dict(train=episodes)
    return result


class AlignedPredictor:
    def __init__(self, base, head, keys, *, head_sha256, fold):
        self.base, self.head, self.keys = base, head, frozenset(keys)
        self.fold, self.head_sha256 = fold, head_sha256
        self.checkpoint_hash = digest(dict(protocol=PROTOCOL, base=base.checkpoint_hash,
            heads=head_sha256, fold=fold, calibration='identity', keys=sorted(self.keys)))

    def fork(self):
        return AlignedPredictor(self.base.fork(), self.head, self.keys,
            head_sha256=self.head_sha256, fold=self.fold)

    @torch.no_grad()
    def predict(self, session):
        cursor = session.env.cursor
        ep = session.env.episode
        key = (ep['datasets'][cursor], ep['request_ids'][cursor])
        if key not in self.keys:
            raise ValueError('Unknown request outside the development protocol')
        result = self.base.predict(session)
        state = session.state()
        semantics = self.base.semantic_bank['embeddings'][self.base.semantic_index[key]]
        device = next(self.head.parameters()).device
        features = torch.cat((state[[6, 7, 8, 12, 13, 14, 15, 16]], semantics)).to(device)[None]
        q = self.head.logits(features)[0, :4].sigmoid().cpu()
        return dict(result, quality_prob=torch.cat((q, torch.zeros(1))),
            constraint_prob=torch.cat((1-q, torch.ones(1))))

    def commit(self, action, feedback):
        self.base.commit(action, feedback)


def require_teacher_binding(teacher, predictor):
    if teacher.get('predictor_sha256') != predictor.checkpoint_hash:
        raise ValueError('Teacher / composed predictor binding mismatch')
    if not teacher.get('training_quality', {}).get('satisfied'):
        raise ValueError('New teacher failed its own TRAIN quality gate')


def _plain(value):
    if isinstance(value, torch.Tensor):
        return dict(dtype=str(value.dtype), shape=list(value.shape), values=value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def checkpoint_binding(saved):
    fields = ('protocol', 'predictor_sha256', 'config', 'teacher', 'normalizer',
        'risk_state', 'router', 'initialization', 'training_keys')
    content = {field: saved.get(field) for field in fields}
    if 'credit_reliability_state' in saved:
        content['credit_reliability_state'] = saved['credit_reliability_state']
    return digest(_plain(content))


def verify_checkpoint(saved, predictor):
    if (saved.get('protocol') != PROTOCOL or saved.get('binding') != checkpoint_binding(saved)
            or saved.get('predictor_sha256') != predictor.checkpoint_hash):
        raise ValueError('Frozen aligned decision-state binding mismatch')
    reliable = saved.get('config', {}).get('credit_reliability', False)
    if reliable:
        from .credit_reliability import CreditReliability

        if (not hasattr(predictor, 'rule') or 'credit_reliability_state' not in saved
                or CreditReliability.from_state(saved['credit_reliability_state']).state()
                != predictor.rule.state()):
            raise ValueError('Frozen credit reliability rule binding mismatch')
    elif 'credit_reliability_state' in saved:
        raise ValueError('Unexpected credit reliability state in legacy checkpoint')
    require_teacher_binding(saved['teacher'], predictor)


def restore_actor(saved, predictor, data, device):
    verify_checkpoint(saved, predictor)
    config = copy.deepcopy(saved['config'])
    normalizer = RunningNormalizer(len(data['state_names']))
    normalizer.mean = saved['normalizer']['mean'].clone().cpu()
    normalizer.std = saved['normalizer']['std'].clone().cpu()
    risks = (None if saved['risk_state'] is None else
        {name: LatencyRisk.from_state(value) for name, value in saved['risk_state'].items()})
    actor = fresh_actor(None, data, config, device)
    actor.load_state_dict(saved['router'])
    actor.eval()
    return actor, normalizer, risks, copy.deepcopy(saved['teacher']), config


def reference_rollout(data, episodes, *, session_factory=None):
    factory = session_factory or (lambda ep, d: MultiNodeSession(ep, d['catalog'], d['nodes'], d['config']))
    rows = []
    for episode_id, ep in enumerate(episodes):
        session = factory(ep, data)
        while not session.env.done:
            started = time.perf_counter()
            cursor = session.env.cursor
            task, request = ep['datasets'][cursor], ep['request_ids'][cursor]
            gate = session.begin_decision(enable_probe=False)
            prior = torch.tensor(data['quality_baseline'][task])
            action = int(prior.masked_fill(~session.mask(), -torch.inf).argmax())
            elapsed = (time.perf_counter()-started)*1000.
            row = session.step(action)
            row.update(gate, episode=episode_id, dataset=task, request_id=request,
                reference_quality=row['quality'], reference_action=action,
                offered_load=float(ep.get('offered_load', 0.)),
                authorization_violation=0, decision_compute_ms=elapsed,
                predicted_latency_s=row.get('latency_s', 0.))
            rows.append(row)
        if hasattr(session.env, 'drain'):
            session.env.drain()
    return rows


def fresh_actor(restored, data, config, device):
    torch.manual_seed(config['seed'])
    n, k = len(data['state_names']), len(data['actions'])
    actor = GRPORouter(n+3*k+quality_budget.feature_width(config, data), k,
        hidden_dim=config['hidden_dim'], clip_ratio=config['clip_ratio'], kl_coef=config['kl_coef'],
        residual_scale=config.get('policy_residual_scale'),
        policy_temperature=config.get('policy_temperature', 1.)).to(device)
    torch.nn.init.zeros_(actor.policy_net[-1].weight)
    torch.nn.init.zeros_(actor.policy_net[-1].bias)
    actor.reference_net.load_state_dict(actor.policy_net.state_dict())
    return actor


def fit_actor(restored, data, predictor, config, output, device):
    """Select only on TRAIN, never on fold E. Epoch zero is an explicit control."""
    reference = fit_quality_reference(data)
    teacher = routing.calibrate_quality_teacher(data, config, reference=reference,
        risk_models=restored['risk_models'], predictor_bundle=predictor)
    (output/'teacher.json').write_text(json.dumps(teacher, indent=2), encoding='utf-8')
    require_teacher_binding(teacher, predictor)
    constraint = QualityConstraint(reference, training_reference='same_stream',
        initial=config.get('quality_dual_initial', 1.),
        maximum=config.get('quality_dual_maximum', 100.))
    actor = fresh_actor(restored, data, config, device)
    initial = copy.deepcopy(actor.state_dict())
    rollout_args = dict(method='rssm', sampling=False, seed=config['seed'],
        enable_probe=config['enable_probe'], risk_models=restored['risk_models'], teacher_quality_state=teacher)
    rows, _ = routing.rollout(actor, data, data['episodes']['train'], predictor,
        restored['normalizer'], config, **rollout_args)
    status = constraint.evaluate(rows)
    if not status['satisfied']:
        raise ValueError('Aligned initialization failed TRAIN quality gate')
    metric = routing.routing_metrics(rows)
    best_rank = constraint.rank(rows, metric['mean_reward'])
    best, best_epoch = copy.deepcopy(initial), 0
    history = [dict(epoch=0, train=metric, quality=status)]
    optimizer = torch.optim.Adam(actor.policy_net.parameters(), lr=config['learning_rate'])
    rng = np.random.default_rng(config['seed'])
    for epoch in range(1, config['epochs']+1):
        began = time.perf_counter()
        ids = rng.choice(len(data['episodes']['train']),
            min(config['episodes_per_epoch'], len(data['episodes']['train'])), replace=False)
        episodes = [data['episodes']['train'][int(i)] for i in ids]
        feedback, batch = routing.collect_groups(actor, data, episodes, predictor,
            restored['normalizer'], config, method='rssm', seed=config['seed']+epoch*10000000,
            enable_probe=config['enable_probe'], risk_models=restored['risk_models'],
            quality_constraint=constraint, teacher_quality_state=teacher)
        actor.train()
        losses = []
        for _ in range(config['update_epochs']):
            optimizer.zero_grad(set_to_none=True)
            loss = actor.compute_loss(**batch,
                exploration_epsilon=config['exploration_epsilon'])['total_loss']
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite aligned GRPO loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.policy_net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        constraint.update(feedback)
        rows, _ = routing.rollout(actor, data, data['episodes']['train'], predictor,
            restored['normalizer'], config, **rollout_args)
        metric = routing.routing_metrics(rows)
        rank = constraint.rank(rows, metric['mean_reward'])
        if rank > best_rank:
            best_rank, best, best_epoch = rank, copy.deepcopy(actor.state_dict()), epoch
        history.append(dict(epoch=epoch, train=metric, quality=constraint.evaluate(rows),
            loss=sum(losses)/len(losses), elapsed_s=time.perf_counter()-began))
        (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        print(f"alignment fold={predictor.fold} epoch={epoch} "
            f"TRAIN joint={metric['joint_satisfaction_rate']:.4f} "
            f"quality_pass={history[-1]['quality']['satisfied']} "
            f"seconds={history[-1]['elapsed_s']:.1f}", flush=True)
    actor.load_state_dict(best)
    actor.eval()
    saved = dict(protocol=PROTOCOL, predictor_sha256=predictor.checkpoint_hash,
        router={k: v.detach().cpu() for k, v in best.items()},
        initialization={k: v.detach().cpu() for k, v in initial.items()},
        teacher=teacher, config=config, best_epoch=best_epoch, selection_split='train',
        training_keys=sorted(predictor.keys.intersection({key for ep in data['episodes']['train']
            for key in zip(ep['datasets'], ep['request_ids'])})),
        normalizer=restored['saved']['normalizer'],
        risk_state=None if restored['risk_models'] is None else
            {name: model.state() for name, model in restored['risk_models'].items()}, deployable=False)
    if config.get('credit_reliability', False):
        saved['credit_reliability_state'] = predictor.rule.state()
    saved['binding'] = checkpoint_binding(saved)
    torch.save(saved, output/'best.pt')
    return actor, initial, teacher, saved


def restore_inputs(root, device):
    for path, expected in PINS.values():
        if file_hash(root/path) != expected:
            raise ValueError('Immutable input hash mismatch: '+path)
    data = torch.load(root/PINS['dataset'][0], weights_only=True, map_location='cpu')
    manifest = dict(files=[dict(path=PINS['predictor'][0], sha256=PINS['predictor'][1])])
    restored = restore_policy(root, manifest, data,
        dict(checkpoint=PINS['policy'][0], seed=2026, method='rssm'), device, {})
    if restored['config'].get('probe_mode', 'legacy') != 'legacy':
        raise ValueError('Alignment protocol currently requires legacy probing, not scenarios')
    bundle = torch.load(root/PINS['heads'][0], weights_only=True, map_location='cpu')
    if bundle.get('protocol') != 'relative_quality_intervention_v1' or bundle.get('deployable') is not False:
        raise ValueError('Expected sealed development-only cross-fit heads')
    keys = [tuple(k) for k in bundle['keys']]
    if len(keys) != 1123 or len(set(keys)) != len(keys) or len(bundle['assignment']) != len(keys):
        raise ValueError('Unexpected development key/assignment protocol')
    if set(bundle['assignment']) != {0, 1, 2}:
        raise ValueError('Expected exactly three cross-fit folds')
    return data, restored, bundle


def run(args):
    started = time.perf_counter()
    root, output = Path(args.root).resolve(), Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    overrides = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    torch.set_num_threads(overrides['cpu_threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU substitution')
    data, restored, bundle = restore_inputs(root, args.device)
    config = dict(restored['config'], **overrides)
    config.pop('quality_budget_calibration_fractions', None)
    config.pop('quality_guard_calibration_margins', None)
    routing._validate_config(config, data)
    if type(config.get('credit_reliability', False)) is not bool:
        raise ValueError('credit_reliability must be a boolean')
    if config.get('credit_reliability', False) and not args.credit_rules:
        raise ValueError('Enabled credit reliability requires --credit-rules')
    keys = set(map(tuple, bundle['keys']))
    assignment = dict(zip(map(tuple, bundle['keys']), bundle['assignment']))
    if config['quality_budget_fraction'] != 1 or config['warmstart_epochs'] != 0:
        raise ValueError('This fixed protocol does not search guards or clone a stale teacher')
    lock = dict(protocol=PROTOCOL, config=config, pins=PINS, device=args.device,
        evaluation='inherited three-fold development; outer 280 sealed',
        selection='TRAIN only, unchanged same-stream per-task floor',
        fixed_quality_head='identity; reused nested cross-fit weights',
        conditional_exposure=['old RSSM', 'old risk', 'old normalizer', 'frozen old TRAIN priors'],
        reserved_scored=False, code_sha256=file_hash(__file__))
    (output/'protocol.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    if file_hash(root/CONTROL[0]) != CONTROL[1]:
        raise ValueError('Immutable old-actor control hash mismatch')
    historical = pd.read_parquet(root/CONTROL[0])
    if (len(historical) != 3229 or historical.duplicated(['task', 'request', 'source_episode', 'source_cursor']).any()
            or set(zip(historical.task, historical.request)) != keys):
        raise ValueError('Historical control does not cover this development stream')
    historical['method'] = 'frozen_old_actor'
    context, positions = [], []
    for i, original in enumerate(data['episodes']['train']):
        ep, selected = filter_episode(original, keys)
        if selected:
            ep['_source_episode'] = i
            context.append(ep)
            positions.append(selected)
    all_rows, outcomes = historical.to_dict('records'), []
    # Reference incurs no model/probe cost; its full causal trajectory is independent.
    reference = reference_rollout(data, context)
    reference_index = {(row['episode'], row['step']): row for row in reference}
    for row in reference:
        ep = context[row['episode']]
        row.update(method='reference_no_probe', task=row['dataset'], request=row['request_id'],
            source_episode=ep['_source_episode'], source_cursor=positions[row['episode']][row['step']],
            evaluation=True, fold=assignment[(row['dataset'], row['request_id'])],
            actual_delta=0., selected_correct=row['quality'], reference_correct=row['quality'])
    all_rows.extend(reference)
    for fold in range(3):
        folder = output/f'fold_{fold}'
        folder.mkdir()
        training_keys = {key for key in keys if assignment[key] != fold}
        excluded = keys-training_keys
        view = training_view(data, training_keys, excluded)
        head = RequestQualityHead(5, 32, 384).to(args.device)
        head.load_state_dict(bundle['folds'][fold]['head_state'])
        head.eval().requires_grad_(False)
        predictor = AlignedPredictor(restored['predictor'], head, keys,
            head_sha256=PINS['heads'][1], fold=fold)
        if config.get('credit_reliability', False):
            from .credit_fit import load_rule
            from .credit_reliability import ReliablePredictor
            rule = load_rule(args.credit_rules, fold, training_keys)
            predictor = ReliablePredictor(predictor, rule, data['quality_baseline'])
            (folder/'credit_rule.json').write_text(json.dumps(rule.state(), indent=2), encoding='utf-8')
            print(f'credit fold={fold}: positive_cells={rule.positive_cells}, reachable_cells={rule.reachable_cells}', flush=True)
            if rule.reachable_cells == 0:
                # Zero initial credit plus strictly negative nonreference deltas
                # implies the frozen reference at every step. Do not train a
                # policy with no legal adaptive action or call it an improvement.
                for method in ('aligned_grpo', 'aligned_teacher'):
                    for original in reference:
                        key = (original['dataset'], original['request_id'])
                        if assignment[key] == fold:
                            all_rows.append(dict(original, method=method, fold=fold,
                                policy_execution='structural_reference_only', reference_fallback=True))
                outcomes.append(dict(fold=fold, status='structural_reference_only',
                    optimizer_steps=0, frozen_match=None, reason='No TRAIN-OOF supported nonnegative alternative',
                    reachable_cells=0, positive_cells=rule.positive_cells))
                continue
        phase = 'frozen restore; no fitting' if args.evaluate_only else 'TRAIN teacher calibration'
        print(f'alignment fold={fold} TRAIN={len(training_keys)} EVAL={len(excluded)}; {phase}', flush=True)
        if args.evaluate_only:
            if not args.checkpoint_dir:
                raise ValueError('Frozen evaluation requires --checkpoint-dir')
            saved = torch.load(Path(args.checkpoint_dir)/f'fold_{fold}'/'best.pt', weights_only=True, map_location='cpu')
            if saved['config'] != config or set(map(tuple, saved['training_keys'])) != training_keys:
                raise ValueError('Frozen TRAIN/config binding mismatch')
            actor, normalizer, risks, teacher, _ = restore_actor(saved, predictor, data, args.device)
            initial = saved['initialization']
            torch.save(saved, folder/'best.pt')
        else:
            try:
                actor, initial, teacher, saved = fit_actor(restored, view, predictor, config, folder, args.device)
            except ValueError as exc:
                # Only a failed empirical quality gate is a reportable negative result.
                if 'quality gate' not in str(exc):
                    raise
                outcomes.append(dict(fold=fold, status='TRAIN_quality_failed', reason=str(exc)))
                continue
            normalizer, risks = restored['normalizer'], restored['risk_models']
        rollout_args = dict(method='rssm', sampling=False, seed=config['seed'],
            enable_probe=config['enable_probe'], risk_models=risks, teacher_quality_state=teacher)
        for method, weights in [('aligned_grpo', saved['router']), ('aligned_teacher', initial)]:
            actor.load_state_dict(weights)
            rows, _ = routing.rollout(actor, data, context, predictor, normalizer, config, **rollout_args)
            selected = []
            for row in rows:
                i, t = row['episode'], row['step']
                key = (row['dataset'], row['request_id'])
                ref = reference_index[(i, t)]
                row.update(method=method, task=key[0], request=key[1], fold=fold,
                    source_episode=context[i]['_source_episode'], source_cursor=positions[i][t],
                    evaluation=assignment[key] == fold, reference_action=ref['reference_action'],
                    reference_correct=ref['quality'], selected_correct=row['quality'],
                    actual_delta=row['quality']-ref['quality'])
                if row['evaluation']:
                    selected.append(row)
            pd.DataFrame(rows).to_parquet(folder/f'{method}_context.parquet', index=False)
            all_rows.extend(selected)
        # Reconstruct a fresh actor and require deterministic frozen action equality.
        reloaded = torch.load(folder/'best.pt', weights_only=True, map_location='cpu')
        fresh, frozen_norm, frozen_risks, frozen_teacher, frozen_config = restore_actor(
            reloaded, predictor, data, args.device)
        again, _ = routing.rollout(fresh, data, context, predictor, frozen_norm, frozen_config,
            method='rssm', sampling=False, seed=frozen_config['seed'],
            enable_probe=frozen_config['enable_probe'], risk_models=frozen_risks,
            teacher_quality_state=frozen_teacher)
        prior = pd.read_parquet(folder/'aligned_grpo_context.parquet')
        frozen_match = [r['joint_action'] for r in again] == prior.joint_action.tolist()
        if not frozen_match:
            raise RuntimeError('Frozen reload changed routing decisions')
        outcomes.append(dict(fold=fold, status='completed', best_epoch=saved['best_epoch'], frozen_match=True))
    frame = pd.DataFrame(all_rows)
    frame.to_parquet(output/'decisions.parquet', index=False)
    table = []
    for method, group in frame.groupby('method', sort=False):
        item = dict(method=method, requests=len(group), unique_requests=len(group[['task', 'request']].drop_duplicates()),
            joint=float(group.joint_satisfied.mean()), quality=float(group.quality.mean()),
            mean_latency_s=float(group.latency_s.mean()), probes=int(group.used_probe.sum()),
            task_success_deltas={str(task): int(g.actual_delta.sum()) for task, g in group.groupby('task')})
        item['quality_pass'] = item['unique_requests'] == len(keys) and all(v >= 0 for v in item['task_success_deltas'].values())
        table.append(item)
    report = dict(protocol=PROTOCOL, complete=len(outcomes) == 3 and all(o['status'] in
        ('completed', 'structural_reference_only') for o in outcomes),
        results=table, folds=outcomes, elapsed_s=time.perf_counter()-started,
        gpu_training_ready=False, reason='Qualification requires complete paired development evidence; no automatic success assertion',
        reserved_scored=False, deployable=False,
        weights_updated=not args.evaluate_only and any(o['status'] == 'completed' for o in outcomes),
        adaptive_folds=sum(o['status'] == 'completed' for o in outcomes),
        structural_reference_fallback_folds=sum(o['status'] == 'structural_reference_only' for o in outcomes),
        control=dict(source=CONTROL[0], sha256=CONTROL[1], reused=True),
        caveat=lock['conditional_exposure']+['development results previously inspected; not a blind test'])
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--root', required=True)
    result.add_argument('--config', required=True)
    result.add_argument('--out-dir', required=True)
    result.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    result.add_argument('--evaluate-only', action='store_true')
    result.add_argument('--checkpoint-dir')
    result.add_argument('--credit-rules')
    return result


if __name__ == '__main__':
    run(parser().parse_args())
