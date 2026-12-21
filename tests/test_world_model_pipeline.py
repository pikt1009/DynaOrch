import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from wmsched_llm.world_model import features, rssm, trainer


@pytest.fixture
def replay_tables():
    rows = []
    for split in ['train', 'validation']:
        for dataset in ['gsm8k', 'mbpp']:
            for i in range(5):
                for action in ['a', 'b']:
                    rows.append(dict(dataset=dataset, split=split, request_id=f'{dataset}_{split}_{i}',
                                     instance_key=action, task_score=float(i % 2), input_tokens=20 + i,
                                     output_tokens=50 + i, inference_latency_ms=1000 if action == 'a' else 1500))
    outcomes = pd.DataFrame(rows)
    profiles = pd.DataFrame([dict(instance_key=k, memory_mb=1000., mean_latency_ms=1000.,
                                 switch_cost_ms=200., load_time_ms=200.) for k in ['a', 'b']])
    requests = outcomes[['dataset', 'split', 'request_id', 'input_tokens']].drop_duplicates().copy()
    requests['predicted_output_tokens'] = 52
    for k in range(5):
        requests[f'prob_{k}'] = .2
    return outcomes, profiles, requests


def test_shared_gpu_queue_and_causal_state(replay_tables):
    from wmsched_llm.world_model.replay import build_episode, STATE_NAMES
    outcomes, profiles, requests = replay_tables
    outcomes = outcomes[outcomes.split == 'train']
    requests = requests[requests.split == 'train'].iloc[:3].reset_index(drop=True)
    times = np.array([0., .1, .2, .3])
    episode = build_episode(requests, outcomes, profiles, times, np.array([0, 1, 0]),
                            registry=['a', 'b'], deadline_s=5., memory_budget_mb=32000.)
    assert episode['rows'][1]['queue_latency_s'] > 1.
    assert episode['rows'][1]['switch_latency_s'] == pytest.approx(.2)
    changed = outcomes.copy()
    key = requests.iloc[0].request_id
    changed.loc[(changed.request_id == key) & (changed.instance_key == 'a'), 'inference_latency_ms'] = 5000.
    changed.loc[changed.request_id == key, 'task_score'] = 1.
    changed.loc[changed.request_id == key, 'output_tokens'] = 5000
    other = build_episode(requests, changed, profiles, times, np.array([0, 1, 0]),
                          registry=['a', 'b'], deadline_s=5., memory_budget_mb=32000.)
    assert torch.equal(episode['state'][0], other['state'][0])
    assert torch.equal(episode['state'][1], other['state'][1])
    assert 'actual_output_tokens' not in STATE_NAMES
    assert 'task_score' not in STATE_NAMES


def test_missing_or_deferred_outcomes_are_rejected(replay_tables):
    from wmsched_llm.world_model.replay import validate_tables
    outcomes, profiles, requests = replay_tables
    for bad in [outcomes.drop(index=0), outcomes.assign(task_score=np.nan)]:
        with pytest.raises(ValueError):
            validate_tables(bad, profiles, requests, ['a', 'b'])


def test_chronological_trace_partitions_do_not_overlap():
    from wmsched_llm.world_model.replay import partition_trace
    frame = pd.DataFrame(dict(timestamp=np.arange(101, dtype=float)))
    train, val = partition_trace(frame, .8)
    assert train.max() < val.min()
    assert not set(train).intersection(val)


def sequence_batch():
    generator = torch.Generator().manual_seed(42)
    state = torch.rand(3, 4, 4, generator=generator)
    return dict(state=state, observation=state + .1, action=torch.rand(3, 4, 2, generator=generator),
                queue_state=torch.rand(3, 4, 1, generator=generator),
                resource_state=torch.rand(3, 4, 3, generator=generator),
                quality=torch.ones(3, 4, 1), latency=torch.ones(3, 4, 1),
                constraint_violation=torch.zeros(3, 4, 1))


def test_sequence_training_reuses_history_and_normalizes_training_only(tmp_path, monkeypatch):
    model = rssm.RSSM(state_dim=4, hidden_dim=8, latent_dim=3, action_dim=2, observation_dim=4, beta=.01)
    batch = sequence_batch()
    validation = {k: v.clone() for k, v in batch.items()}
    validation['state'] += 100
    normalizer = features.RunningNormalizer(4)
    histories = []
    forward = model.forward
    def capture(h, z, *args, **kwargs):
        histories.append(h.detach().clone())
        return forward(h, z, *args, **kwargs)
    monkeypatch.setattr(model, 'forward', capture)
    trainer.train_rssm_sequences(model, batch, validation, epochs=2, batch_size=2,
                                 checkpoint_path=tmp_path / 'best.pt', normalizer=normalizer)
    assert any(h.abs().sum() > 0 for h in histories)
    assert torch.allclose(normalizer.mean, batch['state'].reshape(-1, 4).mean(0))
    saved = torch.load(tmp_path / 'best.pt', weights_only=True)
    assert saved['training_protocol'] == 'recurrent_prior_supervision_v1'
    assert saved['model_config']['beta'] == .01


def test_validation_scores_prior_before_next_observation(monkeypatch):
    model = rssm.RSSM(state_dim=4, hidden_dim=8, latent_dim=3, action_dim=2, observation_dim=4, beta=.01)
    model.eval()
    batch = sequence_batch()
    normalizer = features.RunningNormalizer(4).fit(batch['state'].reshape(-1, 4))
    first = trainer.evaluate_rssm_sequences(model, batch, normalizer, seed=7, return_predictions=True)
    changed = {k: v.clone() for k, v in batch.items()}
    changed['observation'][:, 0] += 20
    other = trainer.evaluate_rssm_sequences(model, changed, normalizer, seed=7, return_predictions=True)
    assert torch.equal(first['predictions']['latency'][:, 0], other['predictions']['latency'][:, 0])
    assert not torch.equal(first['predictions']['latency'][:, 1], other['predictions']['latency'][:, 1])


def test_full_preflight_prepare_training_reload_and_frozen_recheck(tmp_path, replay_tables, monkeypatch):
    from wmsched_llm.world_model import prepare, train
    from wmsched_llm.world_model.replay import sha256
    from wmsched_llm.difficulty.probe_model import FEATURE_SCHEMA
    import yaml
    outcomes, profiles, requests = replay_tables
    profiles.to_parquet(tmp_path / 'profiles.parquet')
    pd.DataFrame(dict(timestamp=np.arange(240, dtype=float))).to_parquet(tmp_path / 'trace.parquet')
    first = tmp_path / 'stage1.pt'
    torch.save(dict(output_token_priors={'gsm8k': 52, 'mbpp': 52}, length_normalization_max=2048), first)
    torch.save(dict(stage1_sha256=sha256(first)), tmp_path / 'stage2.pt')
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    config = dict(seed=2026, profiles=str(tmp_path / 'profiles.parquet'), trace=str(tmp_path / 'trace.parquet'),
                  stage1_checkpoint=str(first), stage2_checkpoint=str(tmp_path / 'stage2.pt'),
                  data_root=str(tmp_path / 'processed'), difficulty_cache_dir=str(cache_dir),
                  trace_train_fraction=.7, sequence_length=4, train_episodes=3, validation_episodes=2,
                  offered_load_levels=[.6, 1.2], deadline_s=5., memory_budget_mb=32000.,
                  epochs=2, batch_size=2, hidden_dim=8, latent_dim=3, beta=.01,
                  learning_rate=.001, patience=2, cpu_threads=1)
    for phase in ['train', 'validation']:
        selected = outcomes[outcomes.split == phase]
        result_path = tmp_path / f'{phase}_outcomes.parquet'
        selected.to_parquet(result_path)
        labels = requests[requests.split == phase][['dataset', 'split', 'request_id']].copy()
        labels['label'] = 'level_0'
        labels_path, probes_path = tmp_path / f'{phase}_labels.parquet', tmp_path / f'{phase}_probes.parquet'
        labels.to_parquet(labels_path)
        labels.drop(columns='label').assign(protocol_hash='p').to_parquet(probes_path)
        processed = []
        for name in ['gsm8k', 'mbpp']:
            directory = tmp_path / 'processed' / name
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'{phase}.jsonl'
            path.write_text('source benchmark prompts\n')
            processed.append(path)
        signature = dict(schema='probe_features_v1', feature_schema=list(FEATURE_SCHEMA),
                         inputs=[sha256(p) for p in [labels_path, probes_path, first, result_path, *processed]],
                         output_token_priors={'gsm8k': 52, 'mbpp': 52}, length_max=2048)
        torch.save(dict(signature=signature, values=[torch.zeros(len(labels), 15), torch.zeros(len(labels), dtype=torch.long),
            torch.ones(len(labels), 5) / 5, torch.zeros(len(labels), dtype=torch.long), 'p']), cache_dir / f'{phase}.pt')
        config[phase] = dict(outcomes=[str(result_path)], difficulty_labels=str(labels_path), difficulty_probes=str(probes_path))
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config))
    common = ['--config', str(config_path), '--out-dir', str(tmp_path / 'prepared')]
    preflight = prepare.run(prepare.build_parser().parse_args(common + ['--validate-only']))
    assert preflight['train_requests'] == 10
    assert not (tmp_path / 'prepared').exists()
    report = prepare.run(prepare.build_parser().parse_args(common))
    assert report['candidates'] == 2
    dataset = tmp_path / 'prepared' / 'replay.pt'
    saved = torch.load(dataset, weights_only=True)
    assert saved['batches']['train']['state'].shape[:2] == (3, 4)
    training_args = ['--config', str(config_path), '--dataset', str(dataset), '--device', 'cpu']
    result = train.run(train.build_parser().parse_args(training_args + ['--out-dir', str(tmp_path / 'trained')]))
    checkpoint = tmp_path / 'trained' / 'best.pt'
    def forbidden(*a, **k):
        pytest.fail('Frozen world-model evaluation must not train or fit normalization')
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    monkeypatch.setattr(features.RunningNormalizer, 'fit', forbidden)
    frozen = train.run(train.build_parser().parse_args(training_args + [
        '--evaluate-only', '--checkpoint', str(checkpoint), '--out-dir', str(tmp_path / 'evaluated')]))
    assert frozen['metrics'] == pytest.approx(result['validation'])
    assert frozen['weights_updated'] is False
    with pytest.raises(FileExistsError):
        train.run(train.build_parser().parse_args(training_args + ['--out-dir', str(tmp_path / 'trained')]))
