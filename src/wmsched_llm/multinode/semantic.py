"""Frozen prompt-only semantics for the request quality branch, not the RSSM."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from ..difficulty.probe_model import FEATURE_SCHEMA
from ..world_model.replay import sha256


PROTOCOL = 'frozen_stage1_prompt_semantics_v1'
FIELDS = {'protocol', 'keys', 'embeddings', 'stage1_sha256', 'cache_signatures'}


def _request_keys(data):
    keys = {(task, phase, request) for phase in ('train', 'validation')
            for ep in data['episodes'][phase]
            for task, request in zip(ep['datasets'], ep['request_ids'])}
    pairs = [(task, request) for task, _, request in keys]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Semantic request keys overlap TRAIN and validation')
    return keys


def validate_semantics(bank, data):
    if set(bank) != FIELDS or bank.get('protocol') != PROTOCOL:
        raise ValueError('Semantic payload must contain only frozen prompt features and provenance')
    keys = bank['keys']
    if (not isinstance(keys, (list, tuple)) or not keys
            or any(not isinstance(key, (list, tuple)) or len(key) != 3
                   or any(not isinstance(value, str) or not value for value in key) for key in keys)):
        raise ValueError('Invalid semantic request keys')
    keys = [tuple(key) for key in keys]
    if len(set(keys)) != len(keys) or set(keys) != _request_keys(data):
        raise ValueError('Semantic keys must uniquely cover both replay splits without fallback')
    vectors = bank['embeddings']
    if (not isinstance(vectors, torch.Tensor) or vectors.dtype != torch.float32 or vectors.ndim != 2
            or vectors.shape[0] != len(keys) or vectors.shape[1] < 1
            or not torch.isfinite(vectors).all()
            or not torch.allclose(vectors.norm(dim=-1), torch.ones(len(keys)), atol=1e-4)):
        raise ValueError('Semantic vectors must be finite normalized float32 prompt embeddings')
    encoder = bank['stage1_sha256']
    if (not isinstance(encoder, str) or len(encoder) != 64
            or encoder != data['provenance'].get('stage1_sha256')):
        raise ValueError('Semantic encoder does not match the frozen replay Stage-1 model')
    signatures = bank['cache_signatures']
    if set(signatures) != {'train', 'validation'}:
        raise ValueError('Semantic cache signatures require both replay splits')
    for signature in signatures.values():
        inputs = signature.get('inputs', [])
        if (signature.get('schema') != 'probe_features_v1'
                or signature.get('feature_schema') != list(FEATURE_SCHEMA)
                or len(inputs) < 3 or inputs[2] != encoder):
            raise ValueError('Semantic source cache feature/encoder signature mismatch')
    return vectors.shape[1]


def semantic_digest(bank):
    metadata = {key: value for key, value in bank.items() if key != 'embeddings'}
    vectors = bank['embeddings'].detach().cpu().contiguous()
    value = hashlib.sha256(json.dumps([metadata, list(vectors.shape)], sort_keys=True).encode())
    value.update(vectors.numpy().tobytes())
    return value.hexdigest()


def semantic_rows(bank, keys, phase):
    index = {tuple(key): row for row, key in enumerate(bank['keys'])}
    try:
        rows = [index[(task, phase, request)] for task, request in keys]
    except KeyError as error:
        raise ValueError('Semantic request features missing for the requested split') from error
    return bank['embeddings'][rows]


def _prompt_paths(keys_path, data_root):
    frame = pd.read_parquet(keys_path, columns=['dataset', 'split'])
    paths = [Path(data_root)/str(dataset)/f'{split}.jsonl'
             for dataset, split in frame[['dataset', 'split']].drop_duplicates().itertuples(index=False)]
    if not paths:
        raise ValueError('Semantic prompt sources are missing')
    return paths


def export_semantics(data, sources, *, data_root):
    expected = _request_keys(data)
    vectors, signatures = {}, {}
    encoder = data['provenance'].get('stage1_sha256')
    for phase in ('train', 'validation'):
        cache_path, keys_path = sources[phase]
        frame = pd.read_parquet(keys_path, columns=['dataset', 'split', 'request_id'])
        if frame.isna().any().any() or frame.duplicated().any() or set(frame['split']) != {phase}:
            raise ValueError('Semantic cache keys require unique rows in the declared split')
        cached = torch.load(cache_path, map_location='cpu', weights_only=True)
        signature = cached.get('signature', {})
        inputs = signature.get('inputs', [])
        prompt_paths = _prompt_paths(keys_path, data_root)
        missing = [str(path) for path in prompt_paths if not path.is_file()]
        if missing:
            raise ValueError(f'Semantic prompt sources are missing: {missing}')
        prompt_hashes = [sha256(path) for path in prompt_paths]
        if (signature.get('schema') != 'probe_features_v1'
                or signature.get('feature_schema') != list(FEATURE_SCHEMA)
                or len(inputs) < 3+len(prompt_hashes) or inputs[0] != sha256(keys_path)
                or inputs[2] != encoder or inputs[-len(prompt_hashes):] != prompt_hashes):
            raise ValueError('Semantic cache signature does not bind key row order, frozen encoder, and prompt sources')
        features = cached['values'][0]
        if (features.ndim != 2 or len(features) != len(frame) or features.shape[1] <= 11
                or (features.shape[1]-11) % 2):
            raise ValueError('Semantic source cache has invalid probe feature dimensions')
        dimension = (features.shape[1]-11)//2
        for row, key in enumerate(frame.itertuples(index=False, name=None)):
            if key in expected:
                vectors[key] = features[row, :dimension].float().clone()
        signatures[phase] = signature
    keys = sorted(vectors)
    if set(keys) != expected:
        raise ValueError('Semantic source caches do not cover every replay request')
    bank = dict(protocol=PROTOCOL, keys=keys, embeddings=torch.stack([vectors[key] for key in keys]),
                stage1_sha256=encoder, cache_signatures=signatures)
    validate_semantics(bank, data)
    return bank


def run(args):
    output = Path(args.out_path)
    if output.exists():
        raise FileExistsError('Never overwrite an existing semantic feature artifact')
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    data = torch.load(args.dataset, map_location='cpu', weights_only=True)
    cache_dir = Path(config['difficulty_cache_dir'])
    if not cache_dir.is_dir():
        raise FileNotFoundError(f'Frozen semantic cache directory is missing: {cache_dir}; no training started')
    encoder = sha256(config['stage1_checkpoint'])
    if encoder != data['provenance'].get('stage1_sha256'):
        raise ValueError('Semantic source config selects a different Stage-1 checkpoint')
    sources = {}
    for phase in ('train', 'validation'):
        keys = Path(config[phase]['difficulty_labels'])
        leading = [sha256(keys), sha256(config[phase]['difficulty_probes']), encoder]
        matches = []
        for path in sorted(cache_dir.glob('*.pt')):
            cached = torch.load(path, map_location='cpu', weights_only=True)
            if cached.get('signature', {}).get('inputs', [])[:3] == leading:
                matches.append(path)
        if len(matches) != 1:
            raise ValueError(f'Need exactly one frozen semantic source cache for {phase}; found {len(matches)}')
        sources[phase] = matches[0], keys
    bank = export_semantics(data, sources, data_root=config['data_root'])
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, output)
    return dict(path=str(output), requests=len(bank['keys']), dimension=bank['embeddings'].shape[1],
                semantic_sha256=semantic_digest(bank), weights_updated=False)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/world_model_autodl_v2.yaml')
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--out-path', required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(build_parser().parse_args()), indent=2))
