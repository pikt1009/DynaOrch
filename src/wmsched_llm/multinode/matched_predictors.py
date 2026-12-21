"""Attach one frozen quality estimator to existing immutable base predictors."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from .residual import base_state_digest, base_predictor_digest
from .routing import _bundle
from .session import MultiNodeSession
from ..world_model.replay import sha256


PROTOCOL = 'shared_frozen_request_quality_comparison_v1'
BUDGET_KEYS = ('epochs', 'batch_size', 'learning_rate', 'hidden_dim', 'latent_dim',
               'beta', 'auxiliary_weight', 'residual_scale_s', 'patience', 'training_seed')


def quality_digest(saved):
    return base_state_digest({key.removeprefix('request_quality.'): value
        for key, value in saved['model'].items() if key.startswith('request_quality.')})


def compose(dataset, quality_checkpoint, base_checkpoint, out_dir, *, method):
    if method not in ('mlp_capacity', 'rssm_reset'):
        raise ValueError('Shared-quality comparison requires a supported control method')
    output = Path(out_dir)
    if output.exists():
        raise FileExistsError('Never overwrite a composed predictor')
    inputs = [Path(dataset), Path(quality_checkpoint), Path(base_checkpoint)]
    hashes = {str(path): sha256(path) for path in inputs}
    data = torch.load(dataset, map_location='cpu', weights_only=True)
    data_hash = hashes[str(Path(dataset))]
    source = _bundle(data, data_hash, quality_checkpoint, 'cpu', 'rssm')
    target = _bundle(data, data_hash, base_checkpoint, 'cpu', method)
    donor = torch.load(quality_checkpoint, map_location='cpu', weights_only=True)
    base = torch.load(base_checkpoint, map_location='cpu', weights_only=True)
    if (not donor['model_config'].get('quality_action_dim')
            or base['model_config'].get('quality_action_dim', 0)):
        raise ValueError('Use a fitted quality donor and an original head-free base predictor')
    if donor['binding'] != base['binding']:
        raise ValueError('Shared-quality predictor dataset/action binding mismatch')
    for key in BUDGET_KEYS:
        if (key not in donor['config'] or key not in base['config']
                or donor['config'][key] is None or base['config'][key] is None
                or donor['config'][key] != base['config'][key]):
            raise ValueError('Base predictor training budget/seed mismatch: '+key)
    for key in ('feature_dim', 'feedback_dim', 'latent_dim', 'residual_scale_s'):
        if donor['model_config'][key] != base['model_config'][key]:
            raise ValueError('Base predictor feature/scale contract mismatch: '+key)
    shared = copy.deepcopy(base)
    for key in ('quality_action_dim', 'quality_hidden_dim', 'quality_semantic_dim'):
        shared['model_config'][key] = donor['model_config'].get(key, 0)
    shared['model'].update({key: value.clone() for key, value in donor['model'].items()
                            if key.startswith('request_quality.')})
    if 'request_quality_semantics' in donor:
        shared['request_quality_semantics'] = copy.deepcopy(donor['request_quality_semantics'])
    original_metadata = copy.deepcopy(donor['request_quality_training'])
    shared['request_quality_training'] = dict(original_metadata,
        base_state_sha256=base_state_digest(shared['model']),
        base_predictor_sha256=base_predictor_digest(shared), transferred_frozen=True)
    shared['shared_quality_transfer'] = dict(protocol=PROTOCOL,
        quality_source_sha256=hashes[str(Path(quality_checkpoint))],
        base_source_sha256=hashes[str(Path(base_checkpoint))],
        quality_state_sha256=quality_digest(donor),
        source_training_metadata=original_metadata,
        quality_weights_updated=False, base_weights_updated=False,
        scope='same frozen quality head and prompt semantics; distinct frozen latency/history base')
    if (base_predictor_digest(shared) != base_predictor_digest(base)
            or quality_digest(shared) != quality_digest(donor)):
        raise RuntimeError('Composition changed frozen base or quality tensors')
    output.mkdir(parents=True)
    torch.save(shared, output/'best.tmp')
    (output/'best.tmp').replace(output/'best.pt')
    combined = _bundle(data, data_hash, output/'best.pt', 'cpu', method)
    # Equality is checked on both splits and difficulty stresses, without outcome feedback.
    for phase in ('train', 'validation'):
        session = MultiNodeSession(data['episodes'][phase][0], data['catalog'], data['nodes'], data['config'])
        session.begin_decision(enable_probe=False)
        left, right = source.fork(), combined.fork()
        if not torch.equal(left.predict(session)['quality_prob'], right.predict(session)['quality_prob']):
            raise RuntimeError('Transferred quality predictions differ')
        probabilities = session.state()[12:17]
        stresses = .5*probabilities[None]+.5*torch.eye(5)
        if not torch.equal(left.scenarios(session, stresses)['quality_prob'],
                           right.scenarios(session, stresses)['quality_prob']):
            raise RuntimeError('Transferred probe-stress quality predictions differ')
    if any(sha256(path) != value for path, value in hashes.items()):
        raise RuntimeError('A source artifact changed during composition')
    report = dict(protocol=PROTOCOL, method=method, inputs=hashes,
        output_sha256=sha256(output/'best.pt'), base_unchanged=True,
        quality_predictions_match=True, quality_state_sha256=quality_digest(shared),
        semantic_sha256=shared['request_quality_training'].get('semantic_sha256'),
        base_parameter_count=sum(p.numel() for p in target.model.parameters()),
        full_parameter_count=sum(p.numel() for p in combined.model.parameters()),
        rssm_reference_parameter_count=sum(p.numel() for p in source.model.parameters()),
        base_training_budget={key: base['config'].get(key) for key in BUDGET_KEYS},
        weights_updated=False,
        caveat='Controlled development comparison, not a claim of RSSM superiority or physical deployment.')
    (output/'composition.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--quality-checkpoint', required=True)
    parser.add_argument('--base-checkpoint', required=True)
    parser.add_argument('--method', choices=['mlp_capacity', 'rssm_reset'], required=True)
    parser.add_argument('--out-dir', required=True)
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    print(json.dumps(compose(args.dataset, args.quality_checkpoint, args.base_checkpoint,
                             args.out_dir, method=args.method), indent=2))
