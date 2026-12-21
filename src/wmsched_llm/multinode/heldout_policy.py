"""Restore reviewed policies without changing their original training bindings."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from . import quality_budget
from .heldout_inputs import DATASET_SHA256
from .latency_risk import LatencyRisk, PROTOCOL as RISK_PROTOCOL
from .routing import (ROUTING_PROTOCOL, TEACHER_SCORE_PRIOR_PROTOCOL, _bundle,
                      _validate_config, quality_guard_binding)
from .service_quality import QualityConstraint
from .session import digest
from ..routing.grpo import GRPORouter
from ..world_model.features import RunningNormalizer


def extend_test_semantics(predictor, bank):
    """Copy only the feature lookup; verified frozen weights remain shared and intact."""
    original = predictor.semantic_bank
    if original is None:
        raise ValueError('Held-out semantic routing requires an explicit frozen semantic predictor')
    keys, vectors = bank['keys'], bank['embeddings']
    pairs = [(task, request) for task, split, request in keys]
    if (not keys or any(split != 'test' for _, split, _ in keys)
            or len(set(pairs)) != len(keys) or set(pairs).intersection(predictor.semantic_index)):
        raise ValueError('Test semantic keys overlap original splits or are duplicated')
    if (bank['stage1_sha256'] != original['stage1_sha256']
            or bank['cache_signature']['inputs'][2] != original['stage1_sha256']
            or not isinstance(vectors, torch.Tensor) or vectors.dtype != torch.float32
            or vectors.shape != (len(keys), original['embeddings'].shape[1])
            or not torch.isfinite(vectors).all()
            or not torch.allclose(vectors.norm(dim=1), torch.ones(len(keys)), atol=1e-4)):
        raise ValueError('Invalid normalized test semantics or frozen encoder binding')
    result = copy.copy(predictor)
    result.semantic_bank = dict(original, keys=list(original['keys']) + list(keys),
        embeddings=torch.cat((original['embeddings'], vectors), dim=0))
    result.semantic_index = {(task, request): row for row, (task, _, request)
                             in enumerate(result.semantic_bank['keys'])}
    result.heldout_semantic_provenance = {key: value for key, value in bank.items() if key != 'embeddings'}
    return result


def frozen_binding(saved, data, predictor):
    """Reconstruct the legacy routing.run binding, including every frozen guard/CDF."""
    cfg = saved['config']
    binding = dict(dataset_sha256=DATASET_SHA256, contract_hash=data['contract_hash'],
        state_names=data['state_names'], actions=data['actions'], world_model_sha256=predictor.checkpoint_hash,
        feature_protocol='normalized_state_then_ordered_latency_quality_violation_v1',
        feedback_protocol='selected_prior_then_next_arrival_telemetry_before_probe_v1',
        enable_probe=cfg['enable_probe'], method=cfg['method'])
    if cfg.get('latency_risk', False):
        binding.update(latency_risk_protocol=RISK_PROTOCOL,
            latency_risk_state_sha256=digest(saved['latency_risk_state']),
            feature_protocol='normalized_state_then_latency_quality_ecdf_joint_violation_v1')
    if cfg.get('quality_constraint', False):
        constraint = QualityConstraint.from_state(saved['quality_state'])
        binding.update(quality_constraint_protocol=constraint.state()['protocol'],
                       quality_reference_sha256=digest(constraint.reference))
        if constraint.training_reference == 'same_stream':
            binding['quality_training_protocol'] = 'train_paired_quality_first_feedback_v1'
        if cfg.get('quality_evaluation_reference') == 'same_stream':
            evaluation = QualityConstraint.from_state(saved['evaluation_quality_state'])
            binding.update(quality_evaluation_protocol='train_selected_quality_first_same_stream_v1',
                quality_evaluation_reference_sha256=digest(evaluation.reference))
    if cfg.get('forecast_bias_scale', 0.):
        binding.update(value_prior_protocol='expected_joint_quality_latency_v1',
                       forecast_bias_scale=cfg['forecast_bias_scale'])
    if cfg.get('probe_mode', 'legacy') != 'legacy':
        binding['probe_gate_protocol'] = 'halfway_difficulty_sensitivity_cost_filter_v1'
    if cfg.get('policy_residual_scale') is not None:
        binding.update(policy_residual_protocol='bounded_tanh_value_residual_v1',
                       policy_residual_scale=cfg['policy_residual_scale'])
    if cfg.get('policy_temperature', 1.) != 1.:
        binding['policy_temperature'] = cfg['policy_temperature']
    if cfg.get('credit_assignment') == 'return_to_go':
        binding['credit_assignment_protocol'] = 'factual_return_to_go_time_matched_grpo_v1'
    teacher = saved.get('teacher_quality_calibration')
    if teacher is not None:
        binding['quality_teacher_state_sha256'] = digest(teacher)
    if cfg.get('teacher_score_prior', False):
        binding['teacher_score_prior_protocol'] = TEACHER_SCORE_PRIOR_PROTOCOL
    binding.update(quality_guard_binding(cfg, data))
    if quality_budget.enabled(cfg):
        binding['feature_protocol'] += '_task_credit_and_count_log1p_v1'
    return binding


def restore_policy(root, manifest, data, policy, device, predictor_cache):
    root = Path(root)
    saved = torch.load(root / policy['checkpoint'], map_location='cpu', weights_only=True)
    if saved.get('protocol') != ROUTING_PROTOCOL:
        raise ValueError('Unrecognized frozen policy protocol')
    cfg = saved['config']
    _validate_config(cfg, data)
    if cfg['seed'] != policy['seed'] or cfg['method'] not in ('rssm', 'mlp_capacity', 'rssm_reset'):
        raise ValueError('Frozen policy method/seed mismatch')
    method = policy['method']
    if (method in ('rssm', 'mlp_capacity', 'rssm_reset') and cfg['method'] != method
            or method not in ('rssm', 'mlp_capacity', 'rssm_reset') and cfg['method'] != 'rssm'
            or cfg['enable_probe'] != (method != 'no_probe')
            or cfg.get('latency_risk', False) != (method != 'no_latency_risk')
            or method == 'no_credit_spending' and cfg['quality_budget_fraction'] != 0):
        raise ValueError('Ablation policy configuration changed')
    predictor_hash = saved['binding']['world_model_sha256']
    if predictor_hash not in predictor_cache:
        paths = [item['path'] for item in manifest['files']
                 if item['sha256'] == predictor_hash and item['path'].endswith('/best.pt')]
        if len(paths) != 1:
            raise ValueError('Need exactly one hash-matched frozen predictor, not a path fallback')
        predictor_cache[predictor_hash] = _bundle(data, DATASET_SHA256, root / paths[0], device, cfg['method'])
    predictor = predictor_cache[predictor_hash]
    if saved['binding'] != frozen_binding(saved, data, predictor):
        raise ValueError('Original policy dataset/predictor/threshold/guard binding mismatch')
    teacher = saved.get('teacher_quality_calibration')
    if (teacher is None or teacher.get('prediction_source') != cfg.get('teacher_quality_source')
            or teacher.get('predictor_sha256') != predictor.checkpoint_hash
            or not teacher['training_quality']['satisfied']):
        raise ValueError('Missing frozen TRAIN teacher calibration')
    if cfg.get('quality_budget_calibration_fractions') is not None:
        if teacher.get('quality_budget_fraction') != cfg.get('quality_budget_fraction'):
            raise ValueError('Frozen TRAIN budget calibration mismatch')
    n, k = len(data['state_names']), len(data['actions'])
    norm = saved['normalizer']
    if (norm['dimension'] != n or any(norm[key].shape != (n,) or not torch.isfinite(norm[key]).all()
            for key in ('mean', 'std')) or (norm['std'] <= 0).any()):
        raise ValueError('Invalid frozen routing normalizer')
    normalizer = RunningNormalizer(n)
    normalizer.mean, normalizer.std = norm['mean'].clone(), norm['std'].clone()
    router = GRPORouter(n + 3 * k + quality_budget.feature_width(cfg, data), k,
        hidden_dim=cfg['hidden_dim'], clip_ratio=cfg['clip_ratio'], kl_coef=cfg['kl_coef'],
        residual_scale=cfg.get('policy_residual_scale'), policy_temperature=cfg.get('policy_temperature', 1.)).to(device)
    router.load_state_dict(saved['router'])
    router.eval().requires_grad_(False)
    if not all(torch.isfinite(value).all() for value in router.state_dict().values()):
        raise ValueError('Nonfinite frozen policy weights')
    risks = ({key: LatencyRisk.from_state(value) for key, value in saved['latency_risk_state'].items()}
             if cfg.get('latency_risk', False) else None)
    if risks is not None and set(risks) != {'current', 'analytic'}:
        raise ValueError('Incomplete frozen risk distributions')
    return dict(saved=saved, config=copy.deepcopy(cfg), router=router, predictor=predictor,
                normalizer=normalizer, risk_models=risks, teacher_quality_state=teacher)
