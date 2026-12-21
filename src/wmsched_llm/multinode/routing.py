"""Causal multi-node trajectory-GRPO; frozen forecasts, factual own-queue returns."""
from __future__ import annotations

import itertools
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .session import MultiNodeSession, digest
from .predictor import FrozenNodePredictor
from .train import validate_dataset
from .residual import matched_mlp_width
from .latency_risk import LatencyRisk, fit_latency_risk, PROTOCOL as RISK_PROTOCOL
from .service_quality import (QualityConstraint, fit_quality_reference, same_stream_quality_reference,
                              paired_training_reference)
from .feasibility import quality_feasibility
from . import quality_budget
from ..routing.grpo import GRPORouter
from ..routing.train import _artifact_path
from ..world_model.features import RunningNormalizer
from ..world_model.replay import sha256


ROUTING_PROTOCOL = 'multinode_trajectory_grpo_v1'
METHODS = ('rssm', 'mlp_capacity', 'rssm_reset', 'analytic', 'none')
QUALITY_GUARD_PROTOCOL = 'authorized_reference_predicted_quality_v1'
QUALITY_GUARD_SCOPES = ('predicted_dominance', 'runner_up', 'task_guarded_runner_up', 'predicted_runner_up', 'predicted_margin', 'predicted_budget')
RUNNER_UP_GUARD_PROTOCOL = 'authorized_reference_plus_runner_up_v1'
TASK_GUARDED_RUNNER_UP_PROTOCOL = 'task_guarded_runner_up_v1'
PREDICTED_RUNNER_UP_PROTOCOL = 'authorized_reference_plus_predicted_runner_up_v1'
TEACHER_SCORE_PRIOR_PROTOCOL = 'frozen_teacher_score_prior_v1'
MARGIN_GUARD_PROTOCOL = 'authorized_reference_train_calibrated_margin_v1'


def _guard_margins(config, tasks):
    values = config.get('quality_guard_margins')
    if (not isinstance(values, dict) or set(values) != set(tasks)
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                   for v in values.values())):
        raise ValueError('Quality guard margins must be finite probabilities for every task')
    return {task: float(values[task]) for task in sorted(values)}


def reward(record):
    return (record['joint_satisfied']+.5*record['quality']
            -.1*min(record['latency_s']/record['deadline_s'], 4.))


def analytic_forecast(session, data):
    count = len(data['actions'])
    estimates = session.env.estimates()
    elapsed = float(session.state()[len(session.nodes)*17])
    latency = torch.zeros(count)
    task = session.env.episode['datasets'][session.env.cursor]
    quality = torch.tensor(data['quality_baseline'][task])
    for a, item in enumerate(session.actions):
        if item['kind'] == 'reject':
            latency[a] = elapsed
        elif session.mask()[a]:
            latency[a] = estimates[(item['node_index'], item['registry_index'])]
    deadline = float(session.env.episode['context'][session.env.cursor, 9])
    return dict(latency_s=latency, quality_prob=quality,
                constraint_prob=1-quality*torch.sigmoid(deadline-latency))


def policy_features(state, forecast, normalizer, *, method, session=None, config=None):
    base = normalizer.transform(state.reshape(1, -1)).clamp(-10., 10.)
    values = torch.stack(((forecast['latency_s']/state[9]).clamp(0., 4.),
                          forecast['quality_prob'], forecast['constraint_prob']), -1).flatten()[None]
    if method == 'none':
        values = torch.zeros_like(values)
    features = torch.cat((base, values), -1)
    if config is not None and quality_budget.enabled(config):
        if session is None or not hasattr(session,'_predicted_quality_budget'):
            raise RuntimeError('Budget policy features require the current causal ledger')
        features=torch.cat((features,session._predicted_quality_budget.features()[None]),-1)
    if not torch.isfinite(features).all():
        raise FloatingPointError('Nonfinite routing features')
    return features


def _score(forecast, deadline):
    quality, latency = forecast['quality_prob'], forecast['latency_s']
    feasibility = forecast.get('deadline_probability', (latency <= deadline).float())
    return quality*feasibility+.5*quality-.1*(latency/deadline).clamp(max=4.)


def _risk_forecast(forecast, task, deadline, risk_models, *, analytic=False):
    if risk_models is None:
        return forecast
    return risk_models['analytic' if analytic else 'current'].apply(forecast, task, deadline)


def second_dispatch_index(prior):
    """Global second-highest dispatch prior. The final action is reject, not a model."""
    dispatch = prior[:-1]
    if dispatch.numel() < 2 or not torch.isfinite(dispatch).all():
        raise ValueError('Runner-up guard needs at least two finite dispatch priors')
    top = int(dispatch.argmax())
    rest = dispatch.clone()
    rest[top] = -torch.inf
    return int(rest.argmax())


def quality_guard_binding(config, data):
    """Default scope keeps the historical binding. A wider scope adds its own fields."""
    if not config.get('quality_guard', False):
        return {}
    scope = config.get('quality_guard_scope', 'predicted_dominance')
    if scope not in QUALITY_GUARD_SCOPES:
        raise ValueError('Invalid quality_guard_scope')
    protocol = (quality_budget.PROTOCOL if scope == 'predicted_budget' else
                QUALITY_GUARD_PROTOCOL if scope == 'predicted_dominance' else
                MARGIN_GUARD_PROTOCOL if scope == 'predicted_margin' else
                RUNNER_UP_GUARD_PROTOCOL if scope == 'runner_up' else
                PREDICTED_RUNNER_UP_PROTOCOL if scope == 'predicted_runner_up' else
                TASK_GUARDED_RUNNER_UP_PROTOCOL)
    fields = dict(quality_guard_protocol=protocol,
        quality_guard_reference_sha256=digest(dict(priors=data['quality_baseline'],
            actions=data['actions'], contract=data['contract_hash'])))
    if scope != 'predicted_dominance':
        fields['quality_guard_scope'] = scope
    if scope == 'predicted_margin':
        fields['quality_guard_margins'] = _guard_margins(config, data['quality_baseline'])
    if scope == 'predicted_budget':
        fields.update(quality_budget_fraction=quality_budget.configured_fraction(config),
            quality_budget_task_order=sorted(data['quality_baseline']),
            quality_budget_reset='zero_each_independent_trajectory')
    return fields


def quality_action_mask(session, data, forecast, config):
    """Filter by frozen predicted quality, never by current answer outcomes."""
    if config.get('credit_reliability', False) and (
            not config.get('quality_guard', False)
            or config.get('quality_guard_scope') != 'predicted_budget'):
        raise ValueError('credit_reliability requires the predicted_budget quality guard')
    allowed = session.mask()
    if not config.get('quality_guard', False):
        return allowed, {}
    scope = config.get('quality_guard_scope', 'predicted_dominance')
    if scope not in QUALITY_GUARD_SCOPES:
        raise ValueError('Invalid quality_guard_scope')
    quality = forecast['quality_prob']
    task = session.env.episode['datasets'][session.env.cursor]
    prior = torch.tensor(data['quality_baseline'][task])
    if (quality.shape != allowed.shape or prior.shape != allowed.shape
            or not torch.isfinite(quality).all() or not torch.isfinite(prior).all()
            or ((quality < 0) | (quality > 1)).any()
            or ((prior < 0) | (prior > 1)).any() or not allowed.any()):
        raise ValueError('Invalid quality guard predictions or reference priors')
    reference = int(prior.masked_fill(~allowed, -torch.inf).argmax())
    runner = None
    if scope == 'predicted_budget':
        ledger=getattr(session,'_predicted_quality_budget',None)
        if ledger is None:
            ledger=quality_budget.PredictedQualityBudget(data['quality_baseline'],fraction=quality_budget.configured_fraction(config))
            session._predicted_quality_budget=ledger
        elif ledger.fraction!=quality_budget.configured_fraction(config):
            raise ValueError('Budget configuration changed inside a trajectory')
        delta_lower=None
        if config.get('credit_reliability',False):
            delta_lower=forecast.get('quality_credit_delta_lower')
            if delta_lower is None:
                raise ValueError('Enabled credit reliability requires bound conservative deltas')
        mask=ledger.prepare(task,session.env.cursor,quality,allowed,reference,delta_lower=delta_lower)
    elif scope in ('predicted_dominance', 'predicted_margin'):
        margin = (_guard_margins(config, data['quality_baseline'])[task]
                  if scope == 'predicted_margin' else 0.)
        mask = allowed & (quality >= quality[reference]-margin)
    else:
        runner = second_dispatch_index(prior)
        chosen = torch.zeros_like(allowed)
        chosen[reference] = True
        if runner != reference and bool(allowed[runner]):
            chosen[runner] = True
        mask = allowed & chosen
        if scope == 'predicted_runner_up' or (scope == 'task_guarded_runner_up' and task == 'gsm8k'):
            mask &= quality >= quality[reference]
    # This also preserves the sole legal reject action when dispatch is impossible.
    if not mask[reference]:
        raise RuntimeError('Quality guard removed its authorized reference')
    audit = dict(quality_guard_reference_action=reference,
        quality_guard_reference_prediction=float(quality[reference]),
        quality_guard_blocked_actions=int((allowed & ~mask).sum()),
        quality_guard_mask=mask.tolist())
    if scope == 'predicted_budget':
        audit.update(quality_guard_scope=scope)
    elif scope == 'predicted_margin':
        audit.update(quality_guard_scope=scope, quality_guard_margin=margin)
    elif scope != 'predicted_dominance':
        audit.update(quality_guard_scope=scope, quality_guard_runner_up_action=int(runner))
    return mask, audit


def forecast_value(forecast, deadline):
    quality = forecast['quality_prob']
    joint = torch.minimum(1-forecast['constraint_prob'], quality)
    return joint+.5*quality-.1*(forecast['latency_s']/deadline).clamp(0., 4.)


def candidate_bias(forecast, deadline, allowed, config, *, method):
    scale = config.get('forecast_bias_scale', 0.)
    if not scale or method == 'none':
        return None
    values = forecast_value(forecast, deadline)
    if not torch.isfinite(values).all() or not allowed.any():
        raise ValueError('Invalid value prior or action mask')
    return ((values-values[allowed].mean())*scale).masked_fill(~allowed, 0.).detach()


def probe_sensitivity_decision(forecast, scenarios, probabilities, allowed, deadline, *, probe_cost_s):
    """Conservative heuristic under difficulty stresses, not calibrated probe VOI."""
    values = forecast_value(forecast, deadline)
    scenario_values = forecast_value(scenarios, deadline).masked_fill(~allowed, -torch.inf)
    current = int(values.masked_fill(~allowed, -torch.inf).argmax())
    relevant = probabilities > 0
    targets = scenario_values.argmax(-1)
    if (targets[relevant] == current).all():
        return dict(allow=False, reason='stable_target', estimated_gain=0.)
    latency = scenarios['latency_s']+probe_cost_s
    joint = torch.minimum(1-scenarios['constraint_prob'], scenarios['quality_prob'])
    after = joint*(latency <= deadline)+.5*scenarios['quality_prob']-.1*(latency/deadline).clamp(0., 4.)
    after = after.masked_fill(~allowed, -torch.inf)
    gain = float((probabilities*after.max(-1).values).sum()-values[current])
    return dict(allow=gain>0, reason='positive_estimated_gain' if gain>0 else 'insufficient_gain',
                estimated_gain=gain)


def routing_gate(session, data, predictor, config, *, method):
    enabled = config.get('enable_probe', True)
    if config.get('probe_mode', 'legacy') == 'legacy':
        return session.begin_decision(enable_probe=enabled)
    gate = session.begin_decision(enable_probe=False)
    gate['probe_decision_mode'] = 'decision_sensitive'
    if not enabled:
        return gate
    task = session.env.episode['datasets'][session.env.cursor]
    if task not in session.config['probe_tasks']:
        gate['probe_status'] = 'task_disabled'
        return gate
    status = session.env.probe_status()
    if status != 'eligible':
        gate['probe_status'] = status
        return gate
    state, allowed = session.state(), session.mask()
    probabilities = state[12:17]
    forecast = predictor.predict(session) if predictor is not None else analytic_forecast(session, data)
    # Halfway probability stresses limit extrapolation; no cached Stage-2 read.
    stresses = .5*probabilities[None]+.5*torch.eye(len(probabilities))
    scenarios = (predictor.scenarios(session, stresses) if predictor is not None else
                 {key: value[None].expand(len(probabilities), -1) for key, value in forecast.items()})
    node = session.env._probe_node()
    cost = (session.env.catalog['probe_budget_s'] + session.nodes[node]['network_rtt_s']
            + float(session.env.node_state(node)[1]))
    decision = probe_sensitivity_decision(forecast, scenarios, probabilities, allowed, state[9], probe_cost_s=cost)
    gate['probe_estimated_gain'] = decision['estimated_gain']
    if not decision['allow']:
        gate['probe_status'] = decision['reason']
        return gate
    before = session.env.cursor in session.env.probe_results
    session.env.maybe_probe()
    info = session.env.probe_results.get(session.env.cursor, {})
    gate.update(probe_attempted=session.env.cursor in session.env.probe_results and not before,
                probe_status=info.get('status', 'not_executed'))
    return gate


def _record(session, action, gate, forecast, elapsed_ms, *, episode_id, offered_load):
    # Independent audit, in addition to the execution-time mask check in step().
    target = session.actions[action]
    authorized = session.env.episode['allowed_nodes'][session.env.cursor]
    violation = target['kind'] != 'reject' and target['node_id'] not in authorized
    probe_node = session.env._probe_node()
    probe_violation = bool(gate['probe_attempted'] and
        (probe_node is None or session.nodes[probe_node]['id'] not in authorized))
    if violation or probe_violation:
        raise RuntimeError('Authorization violation before dispatch')
    if 'quality_guard_mask' in gate and not gate['quality_guard_mask'][action]:
        raise RuntimeError('Policy bypassed the predicted quality guard')
    budget_audit=quality_budget.commit(session,action)
    row = session.step(action)
    row.update(budget_audit)
    row.update(gate, episode=episode_id, offered_load=float(offered_load),
        authorization_violation=int(violation or probe_violation),
        decision_compute_ms=elapsed_ms, predicted_latency_s=float(forecast['latency_s'][action]),
        predicted_quality=float(forecast['quality_prob'][action]),
        predicted_violation_probability=float(forecast['constraint_prob'][action]),
        candidate_latency_s=forecast['latency_s'].tolist(),
        candidate_quality=forecast['quality_prob'].tolist())
    if 'deadline_probability' in forecast:
        row['predicted_deadline_probability'] = float(forecast['deadline_probability'][action])
    return row


def rollout(router, data, episodes, predictor_checkpoint, normalizer, config, *, method,
            sampling, seed, enable_probe=True, risk_models=None, teacher_quality_state=None):
    """predictor_checkpoint is a loaded immutable bundle; each episode forks it."""
    if method not in ('rssm', 'mlp_capacity', 'rssm_reset', 'analytic', 'none'):
        raise ValueError('Unknown routing method')
    learned = method in ('rssm', 'mlp_capacity', 'rssm_reset')
    if learned and predictor_checkpoint is None:
        raise ValueError('Learned routing requires its frozen predictor')
    if config.get('latency_risk', False) and risk_models is None:
        raise ValueError('Risk routing requires its bound frozen residual distributions')
    device = next(router.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    records, tensors = [], {key: [] for key in ('states', 'actions', 'action_masks', 'old_log_probs')}
    use_teacher_prior = bool(config.get('teacher_score_prior', False))
    if use_teacher_prior and method == 'none':
        raise ValueError('Teacher score prior requires forecast features')
    use_bias = (config.get('forecast_bias_scale', 0.) > 0 or use_teacher_prior) and method != 'none'
    if use_bias:
        tensors['logit_bias'] = []
    epsilon = config.get('exploration_epsilon', .1) if sampling else 0.
    router.eval()
    for episode_id, ep in enumerate(episodes):
        session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        predictor = predictor_checkpoint.fork() if learned else None
        while not session.env.done:
            started = time.perf_counter()
            gate = routing_gate(session, data, predictor, dict(config, enable_probe=enable_probe), method=method)
            state, allowed = session.state(), session.mask()
            forecast = predictor.predict(session) if learned else analytic_forecast(session, data)
            forecast = _risk_forecast(forecast, ep['datasets'][session.env.cursor], state[9], risk_models,
                                      analytic=not learned)
            allowed, guard = quality_action_mask(session, data, forecast, config)
            gate.update(guard)
            feature = policy_features(state, forecast, normalizer, method=method,session=session,config=config).to(device)
            mask = allowed.to(device).float()[None]
            task = ep['datasets'][session.env.cursor]
            if use_teacher_prior:
                source = None if teacher_quality_state is None else teacher_quality_state.get('prediction_source', 'prior')
                scored = forecast if source == 'world_model' else _risk_forecast(
                    analytic_forecast(session, data), task, state[9], risk_models, analytic=True)
                bias = teacher_score_bias(scored, state[9], allowed, task, teacher_quality_state)
            else:
                bias = candidate_bias(forecast, state[9], allowed, config, method=method)
            bias = None if bias is None else bias.to(device)[None]
            with torch.no_grad():
                logits = router(feature, mask, logit_bias=bias, exploration_epsilon=epsilon)
                probabilities = logits.softmax(-1)
                selected = (torch.multinomial(probabilities, 1, generator=generator).flatten()
                            if sampling else logits.argmax(-1))
                old = logits.log_softmax(-1)[0, selected]
            action = int(selected[0])
            if not session.mask()[action]:
                raise RuntimeError('Policy attempted forbidden dispatch')
            row = _record(session, action, gate, forecast, (time.perf_counter()-started)*1000.,
                          episode_id=episode_id, offered_load=ep['offered_load'])
            row['policy_probabilities'] = probabilities[0].cpu().tolist()
            if use_bias:
                with torch.no_grad():
                    unbiased = int(router(feature, mask).argmax(-1)[0])
                row.update(value_prior=bias[0].cpu().tolist(),
                    value_prior_changed_action=unbiased != int(logits.argmax(-1)[0]))
            records.append(row)
            if sampling:
                for key, value in (('states', feature), ('actions', selected),
                                   ('action_masks', mask), ('old_log_probs', old)):
                    tensors[key].append(value.detach())
                if use_bias:
                    tensors['logit_bias'].append(bias.detach())
            if predictor is not None:
                # step() advances to the next arrival, NOT to all future finishes.
                predictor.commit(action, session.feedback())
        session.env.drain()
    batch = {key: torch.cat(value) for key, value in tensors.items()} if sampling else None
    return records, batch


def training_returns(rows, *, credit='trajectory', quality_constraint=None):
    if not rows or credit not in ('trajectory', 'return_to_go'):
        raise ValueError('Nonempty trajectory and a declared credit assignment are required')
    if credit == 'trajectory':
        value = sum(map(reward, rows))/len(rows)
        if quality_constraint is not None:
            value += quality_constraint.adjustment(rows)
        return [value]*len(rows)
    values, future = [], 0.
    for row in reversed(rows):
        future += reward(row)
        if quality_constraint is not None:
            future += quality_constraint.adjustment([row])
        values.append(future/len(rows))
    return list(reversed(values))


def collect_groups(router, data, episodes, predictor_checkpoint, normalizer, config, *,
                   method, seed, enable_probe=True, risk_models=None, quality_constraint=None,
                   teacher_quality_state=None):
    records, batches = [], []
    if config['group_size'] < 2 or not episodes:
        raise ValueError('Trajectory GRPO needs episodes and at least two samples')
    offset, credit = 0, config.get('credit_assignment', 'trajectory')
    for group, ep in enumerate(episodes):
        group_length = None
        paired = (paired_training_reference(data, ep) if quality_constraint is not None
                  and quality_constraint.training_reference == 'same_stream' else None)
        for sample in range(config['group_size']):
            rows, batch = rollout(router, data, [ep], predictor_checkpoint, normalizer, config,
                method=method, sampling=True, seed=seed+group*100000+sample*1000, enable_probe=enable_probe,
                risk_models=risk_models, teacher_quality_state=teacher_quality_state)
            if group_length is not None and len(rows) != group_length:
                raise ValueError('A sampled trajectory group must cover the same request positions')
            group_length = len(rows)
            if paired is not None:
                if len(paired) != len(rows):
                    raise ValueError('Paired TRAIN reference must cover the exact request stream')
                for row, reference in zip(rows, paired):
                    if any(row[key] != reference[key] for key in ('dataset', 'request_id', 'step')):
                        raise ValueError('Paired TRAIN reference request alignment mismatch')
                    # Feedback is added only after rollout; never an actor input.
                    row.update(reference_action=reference['reference_action'],
                               reference_quality=reference['reference_quality'])
            batch['rewards'] = batch['states'].new_tensor(training_returns(rows, credit=credit,
                quality_constraint=quality_constraint))
            batch['group_ids'] = (torch.arange(len(rows), device=batch['states'].device)+offset
                if credit == 'return_to_go' else
                torch.full((len(rows),), group, device=batch['states'].device, dtype=torch.long))
            for row in rows:
                row.update(trajectory_group=group, trajectory_sample=sample)
            records.extend(rows)
            batches.append(batch)
        offset += group_length
    return records, {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}


def quality_teacher_scores(forecast, deadline, task, quality_state):
    # The reference term is action-constant; only lambda*q/p affects argmax.
    weight = quality_state['multipliers'][task]
    frequency = quality_state['reference']['frequencies'][task]
    return _score(forecast, deadline)+weight/frequency*forecast['quality_prob']


def teacher_score_bias(forecast, deadline, allowed, task, quality_state):
    """Centered teacher scores. Differences, not argmax labels, are the policy prior."""
    if not quality_state or not quality_state.get('training_quality', {}).get('satisfied'):
        raise ValueError('Teacher score prior requires a passed TRAIN quality calibration')
    scores = quality_teacher_scores(forecast, deadline, task, quality_state)
    if scores.shape != allowed.shape or not torch.isfinite(scores).all() or not allowed.any():
        raise ValueError('Invalid teacher score prior')
    return (scores-scores[allowed].mean()).masked_fill(~allowed, 0.).detach()


def calibrate_quality_teacher(data, config, *, reference=None, risk_models=None, predictor_bundle=None):
    """Fixed-budget TRAIN-only calibration; current gold never selects an action."""
    fractions=config.get('quality_budget_calibration_fractions')
    if fractions is not None:
        trials=[];best=None;best_score=-float('inf')
        for value in fractions:
            print('TRAIN budget calibration fraction='+str(value),flush=True)
            trial_config=dict(config,quality_budget_fraction=float(value))
            del trial_config['quality_budget_calibration_fractions']
            trial=calibrate_quality_teacher(data,trial_config,reference=reference,
                risk_models=risk_models,predictor_bundle=predictor_bundle)
            trials.append(dict(fraction=float(value),multipliers=trial['multipliers'],
                training_quality=trial['training_quality'],history=trial['history']))
            score=trial['history'][-1]['joint_satisfaction_rate']
            if trial['training_quality']['satisfied'] and score>best_score:
                best=copy.deepcopy(trial);best_score=score
                best['quality_budget_fraction']=float(value)
        feasible=best is not None
        if best is None:
            best=trial;best['quality_budget_fraction']=float(value)
        best['guard_calibration']=dict(protocol='train_only_predicted_quality_budget_search_v1',
            selection_split='train',objective='joint_satisfaction_rate',candidates=trials,
            feasible_candidate_found=feasible,quality_target='unchanged_per_task_same_stream_reference',
            hard_runtime_guarantee=False)
        return best
    margins = config.get('quality_guard_calibration_margins')
    if margins is not None:
        trials, best, best_score = [], None, -float('inf')
        for margin in margins:
            trial_config = dict(config, quality_guard_margins={task: float(margin)
                                for task in data['quality_baseline']})
            del trial_config['quality_guard_calibration_margins']
            trial = calibrate_quality_teacher(data, trial_config, reference=reference,
                risk_models=risk_models, predictor_bundle=predictor_bundle)
            last = trial['history'][-1]
            passed = trial['training_quality']['satisfied']
            trials.append(dict(margin=float(margin), multipliers=trial['multipliers'],
                training_quality=trial['training_quality'], history=trial['history']))
            score = last['joint_satisfaction_rate']
            # Deterministic ties retain the earlier, smaller margin.
            if passed and score > best_score:
                best, best_score = trial, score
                best['quality_guard_margins'] = trial_config['quality_guard_margins']
        feasible = best is not None
        if best is None:
            # Keep structured failure evidence; run() persists it before failing closed.
            best = trial
            best['quality_guard_margins'] = trial_config['quality_guard_margins']
        best['guard_calibration'] = dict(protocol='train_only_margin_and_teacher_search_v1',
            selection_split='train', objective='joint_satisfaction_rate', candidates=trials,
            feasible_candidate_found=feasible,
            quality_target='unchanged_per_task_same_stream_reference',
            hard_runtime_guarantee=False)
        return best
    reference = fit_quality_reference(data) if reference is None else reference
    constraint = QualityConstraint(reference, initial=config.get('quality_dual_initial', 1.),
                                   maximum=config.get('quality_dual_maximum', 100.))
    rounds = config.get('teacher_quality_calibration_rounds', 8)
    if type(rounds) is not int or rounds < 1:
        raise ValueError('teacher_quality_calibration_rounds must be a positive integer')
    source = config.get('teacher_quality_source', 'prior')
    if source == 'world_model' and predictor_bundle is None:
        raise ValueError('Conditional quality teacher requires its frozen predictor')
    weights, history = dict(constraint.multipliers), []
    for _ in range(rounds):
        trial = dict(reference=reference, multipliers=dict(weights))
        rows = _control_rows(data, data['episodes']['train'], config,
                             risk_models=risk_models, teacher_quality_state=trial,
                             teacher_predictor_bundle=predictor_bundle if source == 'world_model' else None)
        status = constraint.evaluate(rows)
        history.append(dict(multipliers=dict(weights), training_quality=status,
                            joint_satisfaction_rate=sum(r['joint_satisfied'] for r in rows)/len(rows)))
        print('teacher calibration round='+str(len(history))+' '+json.dumps(history[-1], sort_keys=True), flush=True)
        if status['satisfied']:
            break
        next_weights = {task: (value if status['per_task'][task]['satisfied'] else
                              min(constraint.maximum, max(1., value*2.)))
                        for task, value in weights.items()}
        if next_weights == weights:
            break
        weights = next_weights
    final = history[-1]
    return dict(protocol='train_only_quality_constrained_teacher_v1', selection_split='train',
                prediction_source=source,
                predictor_sha256=None if source == 'prior' else predictor_bundle.checkpoint_hash,
                reference=copy.deepcopy(reference), multipliers=final['multipliers'],
                training_quality=final['training_quality'], history=history,
                calibration_rounds_limit=rounds, maximum=constraint.maximum)


def teacher_batch(data, predictor_bundle, normalizer, config, *, method, risk_models=None,
                  teacher_quality_state=None):
    """Training episodes only; teacher sees causal analytic forecasts, not outcomes."""
    learned = method in ('rssm', 'mlp_capacity', 'rssm_reset')
    if learned and predictor_bundle is None:
        raise ValueError('Learned warmstart requires its frozen predictor')
    tensors = {key: [] for key in ('states', 'actions', 'action_masks')}
    use_bias = config.get('forecast_bias_scale', 0.) > 0 and method != 'none'
    if use_bias:
        tensors['logit_bias'] = []
    for ep in data['episodes']['train']:
        session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        predictor = predictor_bundle.fork() if learned else None
        while not session.env.done:
            routing_gate(session, data, predictor, config, method=method)
            state, allowed = session.state(), session.mask()
            causal = analytic_forecast(session, data)
            forecast = predictor.predict(session) if learned else causal
            task = ep['datasets'][session.env.cursor]
            causal = _risk_forecast(causal, task, state[9], risk_models, analytic=True)
            forecast = _risk_forecast(forecast, task, state[9], risk_models, analytic=not learned)
            allowed, _ = quality_action_mask(session, data, forecast, config)
            if config.get('warmstart_teacher') == 'quality_constrained':
                if teacher_quality_state is None or not teacher_quality_state['training_quality']['satisfied']:
                    raise ValueError('Constrained teacher requires passed TRAIN-only quality calibration')
                teacher_forecast = forecast if teacher_quality_state.get('prediction_source') == 'world_model' else causal
                scores = quality_teacher_scores(teacher_forecast, state[9], task, teacher_quality_state)
            else:
                scores = causal['quality_prob'] if config.get('warmstart_teacher', 'analytic') == 'quality_first' else _score(causal, state[9])
            action = int(scores.masked_fill(~allowed, -torch.inf).argmax())
            tensors['states'].append(policy_features(state, forecast, normalizer, method=method,session=session,config=config))
            tensors['actions'].append(torch.tensor([action]))
            tensors['action_masks'].append(allowed.float()[None])
            if use_bias:
                tensors['logit_bias'].append(candidate_bias(forecast, state[9], allowed, config, method=method)[None])
            quality_budget.commit(session,action)
            session.step(action)
            if predictor is not None:
                predictor.commit(action, session.feedback())
        session.env.drain()
    if not tensors['actions']:
        raise ValueError('Warmstart requires training requests')
    return {key: torch.cat(value) for key, value in tensors.items()}


def warmstart_policy(router, batch, config):
    """Fixed-budget masked behavior cloning, followed by a frozen reference sync."""
    started = time.perf_counter()
    device = next(router.parameters()).device
    batch = {key: value.to(device) for key, value in batch.items()}
    count = len(batch['actions'])
    generator = torch.Generator().manual_seed(config['seed'])
    optimizer = torch.optim.Adam(router.policy_net.parameters(), lr=config['warmstart_learning_rate'])

    def measure():
        router.eval()
        with torch.no_grad():
            logits = router(batch['states'], batch['action_masks'], logit_bias=batch.get('logit_bias'))
            loss = torch.nn.functional.cross_entropy(logits, batch['actions'])
            accuracy = logits.argmax(-1).eq(batch['actions']).float().mean()
        return float(loss), float(accuracy)

    initial_loss, _ = measure()
    for _ in range(config['warmstart_epochs']):
        router.train()
        order = torch.randperm(count, generator=generator)
        for ids in order.split(config['warmstart_batch_size']):
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = router(batch['states'][ids], batch['action_masks'][ids],
                            logit_bias=None if 'logit_bias' not in batch else batch['logit_bias'][ids])
            loss = torch.nn.functional.cross_entropy(logits, batch['actions'][ids])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite teacher loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.policy_net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
    final_loss, accuracy = measure()
    router.reference_net.load_state_dict(router.policy_net.state_dict())
    router.reference_net.requires_grad_(False)
    protocol = ('train_only_quality_constrained_teacher_v1' if config.get('warmstart_teacher') == 'quality_constrained'
                else 'train_only_quality_first_teacher_v1' if config.get('warmstart_teacher', 'analytic') == 'quality_first'
                else 'train_only_analytic_risk_teacher_v1' if config.get('latency_risk', False)
                else 'train_only_analytic_teacher_v1')
    return dict(protocol=protocol, teacher_samples=count,
        epochs=config['warmstart_epochs'], teacher_initial_loss=initial_loss,
        teacher_final_loss=final_loss, teacher_accuracy=accuracy,
        elapsed_s=time.perf_counter()-started)


def export_initialization_checkpoint(saved, path):
    """The frozen reference is exactly the post-warmstart, pre-GRPO policy."""
    if saved.get('initialization', {}).get('protocol') not in ('train_only_analytic_teacher_v1',
            'train_only_quality_first_teacher_v1', 'train_only_analytic_risk_teacher_v1',
            'train_only_quality_constrained_teacher_v1', TEACHER_SCORE_PRIOR_PROTOCOL):
        raise ValueError('Checkpoint has no teacher initialization')
    path = Path(path)
    if path.exists():
        raise FileExistsError('Never overwrite an initialization checkpoint')
    initial = copy.deepcopy(saved)
    for key in initial['router']:
        if key.startswith('policy_net.'):
            initial['router'][key] = initial['router'][key.replace('policy_net.', 'reference_net.', 1)].clone()
    initial['best_epoch'] = 0
    initial['training_diagnostics'] = dict(optimizer_steps=0, max_gradient_norm=0., nonzero_advantage_groups=0)
    if 'initial_quality_state' in initial:
        initial['quality_state'] = copy.deepcopy(initial['initial_quality_state'])
    torch.save(initial, path)


def routing_metrics(records):
    if not records:
        raise ValueError('Cannot evaluate an empty request set')
    frame = pd.DataFrame(records)
    counts = frame.instance_key.value_counts()
    nodes = frame.node_id.dropna().value_counts()
    cross_node, same_node = 0, 0
    previous = None
    for row in records:
        if row['rejected']:
            continue
        target = (row['node_id'], row['instance_key'])
        stream = (row.get('trajectory_group'), row.get('trajectory_sample'), row['episode'])
        if previous is not None and previous[0] == stream:
            cross_node += int(previous[1][0] != target[0])
            same_node += int(previous[1][0] == target[0] and previous[1][1] != target[1])
        previous = (stream, target)
    result = dict(requests=len(frame), quality_success_rate=float(frame.quality.mean()),
        joint_satisfaction_rate=float(frame.joint_satisfied.mean()),
        mean_latency_s=float(frame.latency_s.mean()), p95_latency_s=float(frame.latency_s.quantile(.95)),
        deadline_satisfaction_rate=float((frame.latency_s<=frame.deadline_s).mean()),
        mean_reward=float(np.mean([reward(r) for r in records])),
        rejected_requests=int(frame.rejected.sum()), authorization_violations=int(frame.authorization_violation.sum()),
        probe_attempts=int(frame.probe_attempted.sum()), successful_probes=int(frame.used_probe.sum()),
        probe_rate=float(frame.used_probe.mean()), probe_gate_counts={str(k): int(v) for k,v in frame.probe_status.value_counts().items()},
        cumulative_probe_service_s=float(frame.probe_s.sum()),
        request_target_changes=sum(int(r.get('forwarded', False)) for r in records),
        cross_node_target_changes=cross_node, same_node_configuration_changes=same_node,
        model_reload_count=int(frame.switched.sum()), cumulative_switching_cost_s=float(frame.switch_s.sum()),
        dominant_action_fraction=float(counts.iloc[0]/len(frame)),
        action_counts={str(k): int(v) for k,v in counts.items()},
        node_counts={str(k): int(v) for k,v in nodes.items()},
        mean_decision_compute_ms=float(frame.decision_compute_ms.mean()),
        latency_prediction_mae_s=float((frame.predicted_latency_s-frame.latency_s).abs().mean()),
        deadline_false_feasible_rate=float(((frame.predicted_latency_s<=frame.deadline_s)
                                           & (frame.latency_s>frame.deadline_s)).mean()))
    if 'value_prior_changed_action' in frame:
        result['value_prior_changed_action_rate'] = float(frame.value_prior_changed_action.mean())
    if 'quality_guard_mask' in frame:
        guarded = frame.quality_guard_mask.notna()
        result.update(quality_guard_requests=int(guarded.sum()),
            quality_guard_mean_blocked_actions=float(frame.loc[guarded, 'quality_guard_blocked_actions'].mean()),
            quality_guard_singleton_requests=sum(int(sum(row['quality_guard_mask']) == 1)
                for row in records if 'quality_guard_mask' in row),
            quality_guard_mean_allowed_actions=float(np.mean([sum(row['quality_guard_mask'])
                for row in records if 'quality_guard_mask' in row])),
            quality_guard_reference_action_rate=float((frame.loc[guarded, 'joint_action']
                == frame.loc[guarded, 'quality_guard_reference_action']).mean()),
            quality_guard_prediction_violations=sum(int(not row['quality_guard_mask'][row['joint_action']])
                for row in records if 'quality_guard_mask' in row))
    if 'quality_budget_after' in frame:
        budget=frame.dropna(subset=['quality_budget_after'])
        result.update(quality_budget_minimum_balance=float(budget.quality_budget_after.min()),
            quality_budget_overspends=int((budget.quality_budget_after < -1e-9).sum()),
            quality_budget_spending_requests=int((budget.quality_budget_delta < -1e-12).sum()),
            quality_budget_spent=float(-budget.quality_budget_delta.clip(upper=0.).sum()),
            quality_budget_earned=float(budget.quality_budget_delta.clip(lower=0.).sum()))
    return result


def _control_rows(data, episodes, config, fixed=None, risk_models=None, teacher_quality_state=None,
                  teacher_predictor_bundle=None, score_source='current'):
    if score_source not in ('current', 'analytic'):
        raise ValueError('Unknown control score source')
    records = []
    for episode_id, ep in enumerate(episodes):
        session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        predictor = None if teacher_predictor_bundle is None else teacher_predictor_bundle.fork()
        while not session.env.done:
            started = time.perf_counter()
            gate = (session.begin_decision(enable_probe=config.get('enable_probe', True)) if predictor is None else
                    routing_gate(session, data, predictor, config, method=config['method']))
            forecast = analytic_forecast(session, data) if predictor is None else predictor.predict(session)
            allowed = session.mask()
            forecast = _risk_forecast(forecast, ep['datasets'][session.env.cursor], session.state()[9], risk_models,
                                      analytic=predictor is None)
            allowed, guard = quality_action_mask(session, data, forecast, config)
            gate.update(guard)
            scored = forecast
            if score_source == 'analytic':
                scored = _risk_forecast(analytic_forecast(session, data),
                    ep['datasets'][session.env.cursor], session.state()[9], risk_models, analytic=True)
            scores = (_score(scored, session.state()[9]) if teacher_quality_state is None else
                quality_teacher_scores(scored, session.state()[9], ep['datasets'][session.env.cursor],
                                       teacher_quality_state))
            if fixed is not None and not allowed[-1]:
                eligible = torch.tensor([a['kind']=='dispatch' and fixed.get(a['node_id'])==a['instance_key']
                                         for a in session.actions])
                allowed = allowed & eligible
                if not allowed.any():
                    raise ValueError('Training-selected fixed control has no permitted target')
            action = int(scores.masked_fill(~allowed, -torch.inf).argmax())
            records.append(_record(session, action, gate, forecast, (time.perf_counter()-started)*1000.,
                                   episode_id=episode_id, offered_load=ep['offered_load']))
            if predictor is not None:
                predictor.commit(action, session.feedback())
        session.env.drain()
    return records


def select_fixed_per_node(data, config, risk_models=None):
    # Controls retain their original unguarded definition in both experiment arms.
    config = dict(config, quality_guard=False)
    pools = [[data['catalog']['registry'][i] for i in node['instances']] for node in data['nodes']]
    best, score = None, -float('inf')
    for choices in itertools.product(*pools):
        fixed = {node['id']: choice for node, choice in zip(data['nodes'], choices)}
        rows = _control_rows(data, data['episodes']['train'], config, fixed, risk_models)
        value = sum(map(reward, rows))/len(rows)
        if value > score:
            best, score = fixed, value
    return best


def control_rollouts(data, episodes, config, fixed_per_node, risk_models=None):
    config = dict(config, quality_guard=False)
    result = {}
    for name, fixed in (('analytic_greedy', None), ('train_selected_fixed_per_node', fixed_per_node)):
        rows = _control_rows(data, episodes, config, fixed, risk_models)
        result[name] = dict(metrics=routing_metrics(rows), records=rows)
    return result


def matched_guard_rollouts(data, episodes, config, predictor, risk_models, teacher_state):
    """Own queues, identical frozen predictor/guard/probe rules; only scores differ."""
    if (predictor is None or teacher_state is None
            or teacher_state.get('prediction_source') != 'world_model'
            or not teacher_state.get('training_quality', {}).get('satisfied')):
        raise ValueError('Matched controls require a calibrated conditional teacher')
    result = {}
    for name, source in (('teacher_matched_guard', 'current'), ('analytic_score_matched_guard', 'analytic')):
        rows = _control_rows(data, episodes, config, risk_models=risk_models,
            teacher_quality_state=teacher_state, teacher_predictor_bundle=predictor, score_source=source)
        result[name] = dict(metrics=routing_metrics(rows), records=rows)
    return result


def _validate_config(config, data):
    fractions=config.get('quality_budget_calibration_fractions')
    if config.get('quality_guard_scope')=='predicted_budget':
        quality_budget.configured_fraction(config)
        if (not config.get('quality_guard') or not config.get('quality_constraint')
                or config.get('warmstart_teacher')!='quality_constrained'
                or config.get('teacher_quality_source')!='world_model'
                or config.get('quality_guard_calibration_margins') is not None):
            raise ValueError('Predicted budget requires the unchanged conditional quality constraint and no margin search')
    if fractions is not None and (config.get('quality_guard_scope')!='predicted_budget'
            or not isinstance(fractions,list) or not fractions or len(fractions)>8
            or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in fractions)
            or fractions!=sorted(set(fractions)) or fractions[0]!=0.):
        raise ValueError('Budget calibration requires a fixed ordered fraction grid starting at zero')
    if config.get('credit_assignment', 'trajectory') not in ('trajectory', 'return_to_go'):
        raise ValueError('Invalid credit_assignment')
    if config.get('quality_evaluation_reference', 'training_absolute') not in ('training_absolute', 'same_stream'):
        raise ValueError('Invalid quality_evaluation_reference')
    if config.get('quality_training_reference', 'training_absolute') not in ('training_absolute', 'same_stream'):
        raise ValueError('Invalid quality_training_reference')
    if (config.get('quality_training_reference') == 'same_stream'
            and (not config.get('quality_constraint') or config.get('quality_evaluation_reference') != 'same_stream')):
        raise ValueError('Paired quality training requires same-stream quality evaluation and constraint')
    for key in ('latency_risk', 'quality_constraint', 'quality_preflight', 'quality_guard'):
        if type(config.get(key, key == 'quality_preflight')) is not bool:
            raise ValueError(f'{key} must be boolean')
    if config.get('quality_guard_scope', 'predicted_dominance') not in QUALITY_GUARD_SCOPES:
        raise ValueError('Invalid quality_guard_scope')
    if config.get('quality_guard_scope') == 'predicted_margin':
        _guard_margins(config, data.get('quality_baseline', ('gsm8k', 'mbpp')))
    margins = config.get('quality_guard_calibration_margins')
    if margins is not None:
        if (not config.get('quality_guard') or config.get('quality_guard_scope') != 'predicted_margin'
                or config.get('warmstart_teacher') != 'quality_constrained'
                or not isinstance(margins, list) or not margins or len(margins) > 16
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in margins)
                or margins != sorted(set(margins)) or margins[0] != 0.):
            raise ValueError('Margin calibration requires an ordered fixed grid starting at zero and a constrained teacher')
    if type(config.get('matched_guard_controls', False)) is not bool:
        raise ValueError('matched_guard_controls must be boolean')
    if config.get('matched_guard_controls', False) and (not config.get('quality_guard')
            or not config.get('quality_constraint') or config.get('teacher_quality_source') != 'world_model'
            or config.get('warmstart_teacher') != 'quality_constrained'
            or config.get('method') not in ('rssm', 'rssm_reset', 'mlp_capacity')):
        raise ValueError('Matched guard controls require a frozen conditional teacher and quality guard')
    if config.get('warmstart_teacher', 'analytic') not in ('analytic', 'quality_first', 'quality_constrained'):
        raise ValueError('Invalid warmstart teacher')
    if config.get('teacher_score_prior', False) and config.get('warmstart_teacher') != 'quality_constrained':
        raise ValueError('Teacher score prior requires the quality-constrained teacher')
    if type(config.get('teacher_score_prior', False)) is not bool:
        raise ValueError('teacher_score_prior must be boolean')
    if config.get('warmstart_teacher') == 'quality_constrained':
        if config.get('teacher_score_prior', False) and config.get('forecast_bias_scale', 0.):
            raise ValueError('Teacher score prior cannot be combined with a different forecast bias')
        if config.get('teacher_score_prior', False) and config.get('warmstart_epochs', 0):
            raise ValueError('Teacher score prior replaces behavior cloning; keep warmstart_epochs at 0')
        if (not config.get('quality_constraint') or config.get('quality_training_reference') != 'same_stream'
                or (config.get('warmstart_epochs', 0) < 1 and not config.get('teacher_score_prior', False))):
            raise ValueError('Quality-constrained teacher requires warmstart and paired quality constraints')
        rounds = config.get('teacher_quality_calibration_rounds', 8)
        if type(rounds) is not int or rounds < 1:
            raise ValueError('Invalid teacher_quality_calibration_rounds')
        source = config.get('teacher_quality_source', 'prior')
        if source not in ('prior', 'world_model') or (source == 'world_model'
                and config['method'] not in ('rssm', 'rssm_reset', 'mlp_capacity')):
            raise ValueError('Conditional teacher requires a supported frozen world model')
        if (config.get('quality_guard', False) and source != 'world_model'
                and config['method'] in ('rssm', 'rssm_reset', 'mlp_capacity')):
            raise ValueError('Guarded constrained teacher must use the same conditional predictor as the actor')
    if config.get('latency_risk') and config.get('probe_mode', 'legacy') != 'legacy':
        raise ValueError('Risk routing currently requires the legacy probe gate')
    temperature = config.get('policy_temperature', 1.)
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid policy_temperature')
    cap = config.get('policy_residual_scale')
    if cap is not None and (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0):
        raise ValueError('Invalid policy_residual_scale')
    if cap is not None and config.get('forecast_bias_scale', 0.) <= 0:
        raise ValueError('Bounded residual requires a forecast value prior')
    if config.get('probe_mode', 'legacy') not in ('legacy', 'decision_sensitive'):
        raise ValueError('Invalid probe_mode')
    scale = config.get('forecast_bias_scale', 0.)
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
        raise ValueError('Invalid forecast_bias_scale')
    epochs = config.get('warmstart_epochs', 0)
    if type(epochs) is not int or epochs < 0:
        raise ValueError('warmstart_epochs must be a nonnegative integer')
    if epochs:
        size, rate = config.get('warmstart_batch_size'), config.get('warmstart_learning_rate', 0.)
        if type(size) is not int or size <= 0 or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Invalid warmstart batch size or learning rate')
    for name in ('epochs', 'episodes_per_epoch', 'group_size', 'update_epochs', 'hidden_dim', 'patience', 'cpu_threads'):
        if type(config.get(name)) is not int or config[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if config['group_size'] < 2:
        raise ValueError('group_size must be at least two')
    if config['episodes_per_epoch'] > len(data['episodes']['train']):
        raise ValueError('episodes_per_epoch exceeds available training episodes')
    for name in ('learning_rate', 'clip_ratio', 'kl_coef', 'exploration_epsilon'):
        if not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f'Invalid {name}')
    if config['learning_rate'] == 0 or not 0 < config['clip_ratio'] < 1 or not 0 <= config['exploration_epsilon'] < 1:
        raise ValueError('Invalid learning_rate, clip_ratio or exploration_epsilon')
    if config['method'] not in METHODS or type(config['enable_probe']) is not bool:
        raise ValueError('Invalid routing method or probe setting')
    if type(config['seed']) is not int or not 0 <= config['seed'] < 2**63:
        raise ValueError('Training seed must be an integer in [0, 2**63)')


def _bundle(data, dataset_hash, checkpoint, device, method):
    if method in ('analytic', 'none'):
        return None
    predictor = FrozenNodePredictor(data, dataset_hash, _artifact_path(checkpoint), device)
    model = predictor.model
    if ((method == 'rssm' and (model.kind != 'rssm' or model.history_mode != 'carry'))
            or (method == 'rssm_reset' and (model.kind != 'rssm' or model.history_mode != 'reset'))
            or (method == 'mlp_capacity' and (model.kind != 'mlp' or not predictor.saved_config.get('capacity_match_mlp')))):
        raise ValueError('Frozen predictor kind/history does not match routing method')
    if method == 'mlp_capacity':
        width = matched_mlp_width(len(data['state_names'])+len(data['actions'])+2,
            5*len(data['nodes']), hidden_dim=predictor.saved_config['hidden_dim'],
            latent_dim=predictor.saved_config['latent_dim'])
        if model.hidden_dim != width:
            raise ValueError('Predictor is not the capacity-matched MLP')
    return predictor


def _dataset_root(path):
    resolved = Path(path).resolve()
    return next((parent.parent for parent in resolved.parents if parent.name == 'artifacts'), resolved.parent)


def _predictor_path(value, dataset_path):
    try:
        return _artifact_path(value)
    except FileNotFoundError:
        relative = Path(str(value).replace('\\', '/'))
        return _artifact_path(_dataset_root(dataset_path)/relative)


def _group_breakdown(records, field):
    keys = sorted({row[field] for row in records})
    return {str(key): routing_metrics([r for r in records if r[field] == key]) for key in keys}


def run(args):
    started = time.perf_counter()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    for key, default in (('method', 'rssm'), ('enable_probe', True)):
        config.setdefault(key, default)
    for key in ('epochs', 'episodes_per_epoch', 'seed', 'method', 'forecast_bias_scale', 'probe_mode', 'policy_residual_scale', 'policy_temperature'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.disable_probe:
        config['enable_probe'] = False
    if args.disable_latency_risk:
        config['latency_risk'] = False
    if args.disable_quality_constraint:
        config['quality_constraint'] = False
    if args.disable_quality_guard:
        config['quality_guard'] = False
    data = torch.load(args.dataset, map_location='cpu', weights_only=True)
    validate_dataset(data, data['config'])
    data_hash = sha256(args.dataset)
    if config.get('dataset_sha256') and config['dataset_sha256'] != data_hash:
        raise ValueError('Prepared dataset hash does not match experiment')
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory; existing runs are never overwritten')
    saved = None
    if args.evaluate_only:
        if not args.checkpoint:
            raise ValueError('Frozen routing evaluation requires --checkpoint')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if saved.get('protocol') != ROUTING_PROTOCOL:
            raise ValueError('Invalid router checkpoint protocol')
        if args.method is not None and args.method != saved['config']['method']:
            raise ValueError('Explicit method conflicts with frozen policy')
        if args.disable_probe and saved['config']['enable_probe']:
            raise ValueError('Probe override conflicts with frozen policy; train a separate ablation')
        if args.disable_latency_risk and saved['config'].get('latency_risk', False):
            raise ValueError('Risk override conflicts with frozen policy')
        if args.disable_quality_constraint and saved['config'].get('quality_constraint', False):
            raise ValueError('Quality override conflicts with frozen policy')
        if args.disable_quality_guard and saved['config'].get('quality_guard', False):
            raise ValueError('Guard override conflicts with frozen policy')
        if (args.forecast_bias_scale is not None
                and args.forecast_bias_scale != saved['config'].get('forecast_bias_scale', 0.)):
            raise ValueError('Value prior override conflicts with frozen policy')
        if args.probe_mode is not None and args.probe_mode != saved['config'].get('probe_mode', 'legacy'):
            raise ValueError('Probe mode override conflicts with frozen policy')
        if (args.policy_residual_scale is not None
                and args.policy_residual_scale != saved['config'].get('policy_residual_scale')):
            raise ValueError('Residual scale override conflicts with frozen policy')
        if args.policy_temperature is not None and args.policy_temperature != saved['config'].get('policy_temperature', 1.):
            raise ValueError('Temperature override conflicts with frozen policy')
        config = saved['config']
    if getattr(args, 'with_matched_controls', False):
        # Reporting only: no actor/guard change and no retraining of old checkpoints.
        config['matched_guard_controls'] = True
    _validate_config(config, data)
    torch.set_num_threads(config['cpu_threads'])
    training_quality_reference = None
    evaluation_quality_reference = None
    if not saved and config.get('quality_constraint', False):
        training_quality_reference = fit_quality_reference(data)
        evaluation_quality_reference = (same_stream_quality_reference(data)
            if config.get('quality_evaluation_reference') == 'same_stream' else training_quality_reference)
        if config.get('quality_preflight', True):
            capacity = dict(quality_feasibility(data, training_quality_reference,
                evaluation_reference=evaluation_quality_reference), dataset_sha256=data_hash)
            output.mkdir(parents=True, exist_ok=True)
            (output/'quality_feasibility.json').write_text(json.dumps(capacity, indent=2), encoding='utf-8')
            if not capacity['ready_for_training']:
                failures = '; '.join(f"{phase}/{task}: oracle_correct={v['oracle_correct']}, "
                    f"required_correct={v['required_correct']}, requests={v['samples']}"
                    for phase in ('train', 'validation') for task, v in capacity[phase].items()
                    if v['status'] != 'not_ruled_out')
                raise ValueError('Strict task quality is unattainable or a task is missing; '
                                 f'{failures}; see {output/"quality_feasibility.json"}. '
                                 'No predictor or GPU model was loaded.')
    checkpoint = args.world_model_checkpoint or config.get('world_model_checkpoint')
    if config['method'] not in ('analytic', 'none'):
        checkpoint = _predictor_path(checkpoint, args.dataset)
        resolved = checkpoint.resolve()
        try:
            config['world_model_checkpoint'] = resolved.relative_to(_dataset_root(args.dataset)).as_posix()
        except ValueError:
            config['world_model_checkpoint'] = str(resolved)
    teacher_quality_state, teacher_analytic_risk = None, None
    calibration_predictor, calibration_risk_models = None, None
    if config.get('warmstart_teacher') == 'quality_constrained':
        if saved:
            teacher_quality_state = saved['teacher_quality_calibration']
        else:
            if config.get('teacher_quality_source') == 'world_model':
                calibration_predictor = _bundle(data, data_hash, checkpoint, 'cpu', config['method'])
            if config.get('latency_risk', False):
                teacher_analytic_risk = fit_latency_risk(data)
                calibration_risk_models = dict(analytic=teacher_analytic_risk,
                    current=teacher_analytic_risk if calibration_predictor is None else fit_latency_risk(data, calibration_predictor))
            teacher_quality_state = calibrate_quality_teacher(data, config, reference=training_quality_reference,
                risk_models=calibration_risk_models, predictor_bundle=calibration_predictor)
            output.mkdir(parents=True, exist_ok=True)
            (output/'teacher_quality_calibration.json').write_text(json.dumps(teacher_quality_state, indent=2), encoding='utf-8')
            print('TRAIN teacher calibration '+json.dumps(dict(multipliers=teacher_quality_state['multipliers'],
                satisfied=teacher_quality_state['training_quality']['satisfied'])), flush=True)
            if not teacher_quality_state['training_quality']['satisfied']:
                raise ValueError('TRAIN teacher quality calibration failed; no GPU model loaded. '
                                 'See teacher_quality_calibration.json; quality floors were not relaxed.')
        if config.get('quality_guard_calibration_margins') is not None:
            fitted = teacher_quality_state.get('quality_guard_margins')
            if fitted is None or (saved and fitted != config.get('quality_guard_margins')):
                raise ValueError('Frozen quality margin calibration/config binding mismatch')
            config['quality_guard_margins'] = copy.deepcopy(fitted)
        if config.get('quality_budget_calibration_fractions') is not None:
            fitted=teacher_quality_state.get('quality_budget_fraction')
            if fitted is None or (saved and fitted!=config.get('quality_budget_fraction')):
                raise ValueError('Frozen quality budget calibration/config binding mismatch')
            config['quality_budget_fraction']=float(fitted)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    predictor = (calibration_predictor if calibration_predictor is not None and args.device == 'cpu' else
                 _bundle(data, data_hash, checkpoint, args.device, config['method']))
    if teacher_quality_state is not None:
        source = config.get('teacher_quality_source', 'prior')
        if teacher_quality_state.get('prediction_source', 'prior') != source:
            raise ValueError('Teacher calibration source/config binding mismatch')
        if source == 'world_model' and (predictor is None
                or teacher_quality_state.get('predictor_sha256') != predictor.checkpoint_hash):
            raise ValueError('Teacher calibration predictor binding mismatch')
        if source == 'prior' and teacher_quality_state.get('predictor_sha256') is not None:
            raise ValueError('Prior teacher must not carry a conditional predictor binding')
    risk_models, risk_state = None, None
    if config.get('latency_risk', False):
        if saved:
            risk_state = saved['latency_risk_state']
            risk_models = {key: LatencyRisk.from_state(value) for key, value in risk_state.items()}
            if set(risk_models) != {'analytic', 'current'}:
                raise ValueError('Invalid frozen risk distributions')
        else:
            risk_models = (calibration_risk_models if calibration_predictor is not None else
                dict(analytic=teacher_analytic_risk or fit_latency_risk(data), current=fit_latency_risk(data, predictor)))
            risk_state = {key: value.state() for key, value in risk_models.items()}
    quality_constraint = None
    evaluation_constraint = None
    if config.get('quality_constraint', False):
        quality_constraint = (QualityConstraint.from_state(saved['quality_state']) if saved else
            QualityConstraint(training_quality_reference,
                initial=config.get('quality_dual_initial', 1.), learning_rate=config.get('quality_dual_learning_rate', 1.),
                maximum=config.get('quality_dual_maximum', 100.),
                training_reference=config.get('quality_training_reference', 'training_absolute')))
        if quality_constraint.training_reference != config.get('quality_training_reference', 'training_absolute'):
            raise ValueError('Frozen training quality reference conflicts with bound configuration')
        if not saved and teacher_quality_state is not None:
            quality_constraint.multipliers = dict(teacher_quality_state['multipliers'])
        if saved:
            evaluation_constraint = (QualityConstraint.from_state(saved['evaluation_quality_state'])
                if config.get('quality_evaluation_reference') == 'same_stream' else quality_constraint)
        else:
            evaluation_constraint = QualityConstraint(evaluation_quality_reference, initial=0.)
        if not saved:
            print('training quality floors '+json.dumps(quality_constraint.reference, sort_keys=True), flush=True)
    initial_quality_state = (saved.get('initial_quality_state') if saved else quality_constraint.state()) if quality_constraint else None
    binding = dict(dataset_sha256=data_hash, contract_hash=data['contract_hash'],
        state_names=data['state_names'], actions=data['actions'],
        world_model_sha256=None if predictor is None else predictor.checkpoint_hash,
        feature_protocol='normalized_state_then_ordered_latency_quality_violation_v1',
        feedback_protocol='selected_prior_then_next_arrival_telemetry_before_probe_v1',
        enable_probe=config['enable_probe'], method=config['method'])
    if risk_models is not None:
        binding.update(latency_risk_protocol=RISK_PROTOCOL, latency_risk_state_sha256=digest(risk_state),
                       feature_protocol='normalized_state_then_latency_quality_ecdf_joint_violation_v1')
    if quality_constraint is not None:
        binding.update(quality_constraint_protocol=quality_constraint.state()['protocol'],
                       quality_reference_sha256=digest(quality_constraint.reference))
        if quality_constraint.training_reference == 'same_stream':
            binding['quality_training_protocol'] = 'train_paired_quality_first_feedback_v1'
        if config.get('quality_evaluation_reference') == 'same_stream':
            binding.update(quality_evaluation_protocol='train_selected_quality_first_same_stream_v1',
                           quality_evaluation_reference_sha256=digest(evaluation_constraint.reference))
    if config.get('forecast_bias_scale', 0.):
        binding.update(value_prior_protocol='expected_joint_quality_latency_v1',
                       forecast_bias_scale=config['forecast_bias_scale'])
    if config.get('probe_mode', 'legacy') != 'legacy':
        binding.update(probe_gate_protocol='halfway_difficulty_sensitivity_cost_filter_v1')
    if config.get('policy_residual_scale') is not None:
        binding.update(policy_residual_protocol='bounded_tanh_value_residual_v1',
                       policy_residual_scale=config['policy_residual_scale'])
    if config.get('policy_temperature', 1.) != 1.:
        binding['policy_temperature'] = config['policy_temperature']
    if config.get('credit_assignment') == 'return_to_go':
        binding['credit_assignment_protocol'] = 'factual_return_to_go_time_matched_grpo_v1'
    if teacher_quality_state is not None:
        binding['quality_teacher_state_sha256'] = digest(teacher_quality_state)
    if config.get('teacher_score_prior', False):
        binding['teacher_score_prior_protocol'] = TEACHER_SCORE_PRIOR_PROTOCOL
    if config.get('quality_guard', False):
        binding.update(quality_guard_binding(config, data))
    if quality_budget.enabled(config):
        binding['feature_protocol']+='_task_credit_and_count_log1p_v1'
    if saved and saved.get('binding') != binding:
        raise ValueError('Policy checkpoint dataset/predictor/protocol binding mismatch')
    n, k = len(data['state_names']), len(data['actions'])
    normalizer = RunningNormalizer(n)
    if saved:
        norm = saved['normalizer']
        for name in ('mean', 'std'):
            if norm[name].shape != (n,) or not torch.isfinite(norm[name]).all():
                raise ValueError('Invalid frozen routing normalizer')
        if (norm['std'] <= 0).any():
            raise ValueError('Invalid frozen routing normalizer std')
        normalizer.mean, normalizer.std = norm['mean'], norm['std']
        fixed = saved['fixed_per_node']
    else:
        normalizer.fit(data['batches']['train']['state'].reshape(-1, n))
        fixed = select_fixed_per_node(data, config, risk_models)
    torch.manual_seed(config['seed'])
    router = GRPORouter(n+3*k+quality_budget.feature_width(config,data), k, hidden_dim=config['hidden_dim'],
                       clip_ratio=config['clip_ratio'], kl_coef=config['kl_coef'],
                       residual_scale=config.get('policy_residual_scale'),
                       policy_temperature=config.get('policy_temperature', 1.)).to(args.device)
    diagnostics = dict(optimizer_steps=0, max_gradient_norm=0., nonzero_advantage_groups=0)
    initialization = dict(protocol='uniform_legal_actions_v1')
    warmstart_training_quality = None
    initial_policy_parameters = None
    if saved:
        router.load_state_dict(saved['router'])
        best_epoch, initial = saved['best_epoch'], saved['initial_validation']
        initial_quality_validation = saved.get('initial_quality_validation')
        diagnostics = saved['training_diagnostics']
        initialization = saved.get('initialization', initialization)
        warmstart_training_quality = saved.get('warmstart_training_quality')
    else:
        # Zero residual: uniform in legacy mode, forecast-guided with a value prior.
        torch.nn.init.zeros_(router.policy_net[-1].weight)
        torch.nn.init.zeros_(router.policy_net[-1].bias)
        router.reference_net.load_state_dict(router.policy_net.state_dict())
        initial_policy_parameters = {key: value.detach().cpu().clone()
                                     for key, value in router.policy_net.state_dict().items()}
        if config.get('warmstart_epochs', 0):
            batch = teacher_batch(data, predictor, normalizer, config, method=config['method'], risk_models=risk_models,
                                  teacher_quality_state=teacher_quality_state)
            initialization = warmstart_policy(router, batch, config)
            print('warmstart '+json.dumps(initialization), flush=True)
        elif config.get('teacher_score_prior', False):
            initialization = dict(protocol=TEACHER_SCORE_PRIOR_PROTOCOL, behavior_cloning=False, epochs=0)
        if config.get('warmstart_epochs', 0) or config.get('teacher_score_prior', False):
            if teacher_quality_state is not None:
                training_check_rows, _ = rollout(router, data, data['episodes']['train'], predictor, normalizer, config,
                    method=config['method'], sampling=False, seed=config['seed'], enable_probe=config['enable_probe'],
                    risk_models=risk_models, teacher_quality_state=teacher_quality_state)
                warmstart_training_quality = quality_constraint.evaluate(training_check_rows)
                (output/'warmstart_training_quality.json').write_text(json.dumps(warmstart_training_quality, indent=2), encoding='utf-8')
                print('TRAIN warmstart quality '+json.dumps(warmstart_training_quality), flush=True)
                if not warmstart_training_quality['satisfied']:
                    reason = ('Teacher-prior policy fails TRAIN quality gate' if config.get('teacher_score_prior', False)
                              else 'Actual warmstart policy fails TRAIN quality gate')
                    raise ValueError(reason+'; GRPO was not started. '
                                     'See warmstart_training_quality.json; no validation threshold was adjusted.')
        reference = copy.deepcopy(router.reference_net.state_dict())
        rows, _ = rollout(router, data, data['episodes']['validation'], predictor, normalizer, config,
            method=config['method'], sampling=False, seed=config['seed'], enable_probe=config['enable_probe'],
            risk_models=risk_models, teacher_quality_state=teacher_quality_state)
        initial = routing_metrics(rows)
        initial_quality_validation = evaluation_constraint.evaluate(rows) if evaluation_constraint else None
        initial_rank = evaluation_constraint.rank(rows, initial['mean_reward']) if evaluation_constraint else initial['mean_reward']
        best, best_epoch, stale, best_score = copy.deepcopy(router.state_dict()), 0, 0, initial_rank
        best_quality_state = quality_constraint.state() if quality_constraint else None
        history = [dict(epoch=0, train_loss=None, **initial)]
        if quality_constraint is not None:
            history[0]['quality_satisfied'] = evaluation_constraint.evaluate(rows)['satisfied']
        optimizer = torch.optim.Adam((p for p in router.parameters() if p.requires_grad), lr=config['learning_rate'])
        selection = np.random.default_rng(config['seed'])
        for epoch in range(1, config['epochs']+1):
            epoch_started = time.perf_counter()
            ids = selection.choice(len(data['episodes']['train']), config['episodes_per_epoch'], replace=False)
            episodes = [data['episodes']['train'][int(i)] for i in ids]
            training_rows, batch = collect_groups(router, data, episodes, predictor, normalizer, config,
                method=config['method'], seed=config['seed']+epoch*10000000, enable_probe=config['enable_probe'],
                risk_models=risk_models, quality_constraint=quality_constraint,
                teacher_quality_state=teacher_quality_state)
            advantages = router.compute_advantages(batch['rewards'], batch['group_ids'])
            diagnostics['nonzero_advantage_groups'] += sum(int(advantages[batch['group_ids']==g].abs().sum()>0)
                for g in batch['group_ids'].unique())
            losses = []
            router.train()
            for _ in range(config['update_epochs']):
                optimizer.zero_grad(set_to_none=True)
                loss = router.compute_loss(**batch, exploration_epsilon=config['exploration_epsilon'])['total_loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite trajectory GRPO loss')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(router.policy_net.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                diagnostics['optimizer_steps'] += 1
                diagnostics['max_gradient_norm'] = max(diagnostics['max_gradient_norm'], float(grad))
                losses.append(float(loss.detach()))
            if quality_constraint is not None:
                quality_constraint.update(training_rows)
            rows, _ = rollout(router, data, data['episodes']['validation'], predictor, normalizer, config,
                method=config['method'], sampling=False, seed=config['seed'], enable_probe=config['enable_probe'],
                risk_models=risk_models, teacher_quality_state=teacher_quality_state)
            metrics = routing_metrics(rows)
            history.append(dict(epoch=epoch, train_loss=sum(losses)/len(losses),
                                epoch_s=time.perf_counter()-epoch_started, **metrics))
            if quality_constraint is not None:
                status = evaluation_constraint.evaluate(rows)
                history[-1].update(quality_satisfied=status['satisfied'], quality_max_shortfall=max(
                    item['shortfall'] for item in status['per_task'].values()),
                    quality_multipliers=json.dumps(quality_constraint.multipliers, sort_keys=True))
                if quality_constraint.training_reference == 'same_stream':
                    history[-1]['training_paired_quality_deltas'] = json.dumps({
                        task: sum(r['quality']-r['reference_quality'] for r in training_rows if r['dataset']==task)
                        /sum(r['dataset']==task for r in training_rows)
                        for task in quality_constraint.reference['targets']
                        if any(r['dataset']==task for r in training_rows)}, sort_keys=True)
            quality_status = '' if quality_constraint is None else f" quality_satisfied={status['satisfied']}"
            print(f"routing epoch={epoch} joint={metrics['joint_satisfaction_rate']:.4f} "
                f"quality={metrics['quality_success_rate']:.4f} p95_s={metrics['p95_latency_s']:.2f} "
                f"probes={metrics['successful_probes']} reward={metrics['mean_reward']:.4f} "
                f"epoch_s={history[-1]['epoch_s']:.1f}"+quality_status, flush=True)
            score = evaluation_constraint.rank(rows, metrics['mean_reward']) if evaluation_constraint else metrics['mean_reward']
            improved = score > best_score if quality_constraint else score > best_score+1e-6
            if improved:
                best, best_score, best_epoch, stale = copy.deepcopy(router.state_dict()), score, epoch, 0
                best_quality_state = quality_constraint.state() if quality_constraint else None
            else:
                stale += 1
            if stale >= config['patience']:
                break
        if any(not torch.equal(reference[key], router.reference_net.state_dict()[key]) for key in reference):
            raise RuntimeError('Reference policy changed during training')
        router.load_state_dict(best)
        if quality_constraint is not None:
            quality_constraint = QualityConstraint.from_state(best_quality_state)
    rows, _ = rollout(router, data, data['episodes']['validation'], predictor, normalizer, config,
        method=config['method'], sampling=False, seed=config['seed'], enable_probe=config['enable_probe'],
        risk_models=risk_models, teacher_quality_state=teacher_quality_state)
    metrics = routing_metrics(rows)
    controls = control_rollouts(data, data['episodes']['validation'], config, fixed, risk_models)
    matched = (matched_guard_rollouts(data, data['episodes']['validation'], config, predictor,
                                    risk_models, teacher_quality_state)
               if config.get('matched_guard_controls', False) else {})
    warnings = ['Development closed-loop FIFO replay on logical nodes; not physical edge deployment or paper SOTA.',
        'H=1 frozen forecasts; GRPO uses complete factual trajectories. No online predictor training.',
        'Synthetic authorization policies do not establish content safety or deadline guarantees.']
    if metrics['dominant_action_fraction'] >= .95:
        warnings.append('At least 95% actions use one configuration; adaptive routing benefit remains unproven.')
    if metrics['successful_probes'] == 0:
        warnings.append('No successful probes: do not claim Stage-2 scheduling benefit; inspect probe gates.')
    if best_epoch == 0:
        warnings.append('No GRPO improvement under checkpoint selection: initialization retained; no GRPO gain can be claimed.')
    if evaluation_constraint is not None and not evaluation_constraint.evaluate(rows)['satisfied']:
        warnings.append('Strict per-task answer quality constraint NOT satisfied; this checkpoint is diagnostic, not a qualified result.')
    if config.get('quality_guard', False):
        warnings.append('Quality guard compares frozen predictions, not true answers; it does not guarantee empirical zero drop.')
        if config.get('quality_guard_scope', 'predicted_dominance') == 'runner_up':
            warnings.append('Runner-up guard keeps the authorized prior reference and the global second dispatch prior; it is not a certified zero-drop rule.')
        if config.get('quality_guard_scope', 'predicted_dominance') == 'predicted_runner_up':
            warnings.append('Predicted runner-up keeps the second dispatch prior only when its frozen prediction is not below the reference; it is not a certified zero-drop rule.')
        if diagnostics['nonzero_advantage_groups'] == 0:
            warnings.append('No nonzero TRAIN group advantages under the quality guard; do not claim effective GRPO learning.')
    if any(metrics['mean_reward'] < item['metrics']['mean_reward'] for item in controls.values()):
        warnings.append('Learned policy is below an unguarded diagnostic control; action constraints differ, so this is not a matched superiority comparison.')
    if config.get('quality_guard_scope') == 'predicted_margin':
        warnings.append('Quality margins are selected using TRAIN only; per-request predicted quality may drop. Empirical per-task validation quality is still required with zero allowed drop.')
    if sha256(args.dataset) != data_hash or (predictor is not None and sha256(_artifact_path(checkpoint)) != predictor.checkpoint_hash):
        raise RuntimeError('Frozen input changed during routing run')
    report = dict(protocol=ROUTING_PROTOCOL, mode='frozen_routing' if saved else 'routing_training',
        weights_updated=not bool(saved) and any(not torch.equal(value.detach().cpu(), initial_policy_parameters[key])
            for key, value in router.policy_net.state_dict().items()),
        grpo_improved_initialization=best_epoch>0, predictor_weights_updated=False,
        method=config['method'], best_epoch=best_epoch, binding=binding,
        initialization=initialization,
        warmstart_only_validation=initial if (config.get('warmstart_epochs', 0)
            or config.get('teacher_score_prior', False)) else None,
        initial_validation=initial, validation=metrics, per_dataset=_group_breakdown(rows, 'dataset'),
        per_load=_group_breakdown(rows, 'offered_load'), training_diagnostics=diagnostics,
        baselines={name: item['metrics'] for name, item in controls.items()}, fixed_per_node=fixed,
        elapsed_s=time.perf_counter()-started, device=args.device, research_warnings=warnings,
        provenance=dict(data['provenance'], policy='own_queue_complete_trajectory_GRPO',
            credit_assignment=config.get('credit_assignment', 'trajectory'),
            predictor='frozen_residual' if predictor is not None else config['method'],
            safety='runtime_dispatch_and_probe_authorization_not_teacher_audit',
            controls_probe_gate='legacy_confidence_task_residency_budget',
            controls_quality_guard=False,
            probe_filter='difficulty_sensitivity_heuristic_not_calibrated_VOI'
                if config.get('probe_mode', 'legacy') != 'legacy' else 'legacy'))
    if quality_constraint is not None:
        report['warmstart_only_quality_constraint'] = initial_quality_validation
        report['training_quality_constraint'] = quality_constraint.state()
        report['quality_constraint'] = dict(evaluation_constraint.evaluate(rows),
            reference=evaluation_constraint.reference, multipliers=quality_constraint.multipliers,
            dual_target_split='train',
            allowed_drop=0., hard_runtime_guarantee=False,
            selection_protocol='feasible_first_then_minimum_task_shortfall_then_raw_reward_v1',
            controls={name: evaluation_constraint.evaluate(item['records']) for name, item in controls.items()})
    if matched:
        report['matched_controls'] = {name: dict(validation=item['metrics'],
            quality_constraint=evaluation_constraint.evaluate(item['records'])) for name, item in matched.items()}
        report['provenance']['matched_controls_quality_guard'] = True
    if risk_state is not None:
        report['latency_risk_state_sha256'] = digest(risk_state)
        warnings.append('Latency ECDF is fitted on TRAIN and frozen; this is H1 risk-aware GRPO, not H4 arrival planning.')
    if teacher_quality_state is not None:
        report.update(teacher_quality_calibration=teacher_quality_state,
                      warmstart_training_quality=warmstart_training_quality)
    output.mkdir(parents=True, exist_ok=True)
    if not saved:
        saved = dict(protocol=ROUTING_PROTOCOL, binding=binding, config=config,
            router={key: value.detach().cpu().clone() for key,value in router.state_dict().items()},
            normalizer=normalizer.state_dict(), best_epoch=best_epoch, fixed_per_node=fixed,
            initial_validation=initial, training_diagnostics=diagnostics)
        saved['initialization'] = initialization
        if teacher_quality_state is not None:
            saved.update(teacher_quality_calibration=teacher_quality_state,
                         warmstart_training_quality=warmstart_training_quality)
        if risk_state is not None:
            saved['latency_risk_state'] = risk_state
        if quality_constraint is not None:
            saved['quality_state'] = quality_constraint.state()
            saved['initial_quality_state'] = initial_quality_state
            saved['initial_quality_validation'] = initial_quality_validation
            saved['evaluation_quality_state'] = evaluation_constraint.state()
        torch.save(saved, output/'best.tmp')
        (output/'best.tmp').replace(output/'best.pt')
        if config.get('warmstart_epochs', 0) or config.get('teacher_score_prior', False):
            export_initialization_checkpoint(saved, output/'initialization.pt')
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
    pd.DataFrame(rows).to_parquet(output/'validation_decisions.parquet', index=False)
    for name, item in controls.items():
        pd.DataFrame(item['records']).to_parquet(output/(name+'_decisions.parquet'), index=False)
    for name, item in matched.items():
        pd.DataFrame(item['records']).to_parquet(output/(name+'_decisions.parquet'), index=False)
    (output/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    inputs = [Path(args.config), Path(args.dataset)]
    if predictor is not None:
        inputs.append(_artifact_path(checkpoint))
    if args.evaluate_only:
        inputs.append(Path(args.checkpoint))
    (output/'manifest.json').write_text(json.dumps(dict(inputs=[dict(path=str(p), sha256=sha256(p)) for p in inputs],
        outputs=[dict(path=p.name, sha256=sha256(p)) for p in output.iterdir() if p.is_file()]), indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/multinode_routing.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--world-model-checkpoint')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--episodes-per-epoch', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--disable-probe', action='store_true')
    parser.add_argument('--disable-latency-risk', action='store_true')
    parser.add_argument('--disable-quality-constraint', action='store_true')
    parser.add_argument('--disable-quality-guard', action='store_true')
    parser.add_argument('--forecast-bias-scale', type=float)
    parser.add_argument('--probe-mode', choices=['legacy', 'decision_sensitive'])
    parser.add_argument('--policy-residual-scale', type=float)
    parser.add_argument('--policy-temperature', type=float)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--with-matched-controls', action='store_true')
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
