import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tests.test_difficulty_hierarchical import training_case, Embedder
from wmsched_llm.difficulty import estimator, probe_model, probe_train, train
from wmsched_llm.difficulty.probe_data import ProbeProtocol
from wmsched_llm.evaluation.generate_outcomes import build_task_prompt
from wmsched_llm.schemas import TaskType


def test_categorical_probe_keeps_bot_separate_and_has_task_specific_heads():
    model = probe_model.ProbeCategoricalDifficultyClassifier(embedding_dim=2, hidden_dims=[8], dropout=0.)
    x = torch.zeros(2, 15)
    x[1, -3] = 1
    with torch.no_grad():
        for head in model.heads:
            head.weight.zero_()
            head.bias.zero_()
        model.heads[0].bias[4] = 8
        model.heads[1].bias[1] = 8
    logits = model(x)
    assert logits.shape == (2, 5)
    assert logits.argmax(1).tolist() == [4, 1]
    assert torch.allclose(logits.softmax(1).sum(1), torch.ones(2))
    x[0, -3] = .5
    with pytest.raises(ValueError, match='task'):
        model(x)


def test_task_balanced_loss_and_training_only_scaling():
    model = probe_model.ProbeCategoricalDifficultyClassifier(embedding_dim=2, hidden_dims=[8])
    fit = torch.randn(20, 15)
    fit[:, -3] = torch.arange(20) % 2
    model.fit_normalization(fit)
    assert torch.allclose(model.feature_mean, fit.mean(0))
    before = model.feature_mean.clone()
    model.eval()
    model(fit * 1 + torch.tensor([100.] * 12 + [0., 100., 100.]))
    assert torch.equal(before, model.feature_mean)
    logits = torch.randn(4, 5)
    labels = torch.tensor([0, 1, 2, 4])
    tasks = torch.tensor([0, 0, 1, 1])
    weights = torch.ones(2, 5)
    loss = probe_train.categorical_probe_loss(logits, labels, tasks, weights)
    repeated = torch.tensor([0, 1, 0, 1, 0, 1, 2, 3])
    assert loss == pytest.approx(probe_train.categorical_probe_loss(
        logits[repeated], labels[repeated], tasks[repeated], weights).item())


def test_categorical_tensor_training_saves_guarded_loadable_checkpoint(tmp_path):
    truth = torch.arange(5).repeat(8)
    tasks = torch.tensor([0] * 20 + [1] * 20)
    x = torch.zeros(40, 15)
    x[:, :5] = torch.nn.functional.one_hot(truth, 5).float()
    x[:, -3] = tasks
    first = torch.tensor([[.6, .1, .1, .1, .1]]).repeat(40, 1)
    output = tmp_path / 'best.pt'
    result = probe_train.train_categorical_stage2_from_tensors(
        train_features=x, train_targets=truth, validation_features=x,
        validation_targets=truth, validation_stage1_probabilities=first,
        validation_stage1_predictions=torch.zeros(40, dtype=torch.long),
        embedding_dim=2, output_path=output, stage1_sha256='a' * 64,
        probe_protocol_hash='p', normalization_metadata={}, hidden_dims=[16],
        dropout=0., epochs=60, batch_size=40, learning_rate=.03,
        max_probe_rate=1., max_severe_rate=1., early_stopping_patience=12)
    state = torch.load(output, weights_only=False)
    assert state['classifier_type'] == 'categorical_probe_v1'
    assert state['cascade_policy_version'] == 'task_guard_v1'
    assert result['accepted'] is True
    assert result['cascade_macro_f1'] > result['stage1_macro_f1']
    loaded = probe_model.ProbeCategoricalDifficultyClassifier(embedding_dim=2, hidden_dims=[16], dropout=0.)
    loaded.load_state_dict(state['model'])
    assert torch.isfinite(loaded(x)).all()


@pytest.fixture
def categorical_case(training_case):
    root, paths, argv = training_case
    stage1 = train.run_training(train.build_parser().parse_args(argv)) / 'best.pt'
    for split in ['train', 'validation', 'test']:
        frame = pd.read_parquet(paths[split][0])[train.RECORD_KEY].copy()
        frame['protocol_hash'] = ProbeProtocol('probe-model', 'rev').protocol_hash()
        frame['probe_prefix'] = 'partial answer'
        frame['output_tokens'] = 4
        frame['mean_normalized_entropy'] = .3
        frame['mean_confidence'] = .6
        frame['probe_latency_ms'] = 12.
        frame.to_parquet(root / f'{split}_probes.parquet')
    config = root / 'probe_config.yaml'
    config.write_text(yaml.safe_dump(dict(classifier_type='categorical_probe_v1', epochs=2,
                                        hidden_dims=[16], batch_size=8, max_probe_rate=.4,
                                        max_severe_underestimation_rate=1., seed=2026)))
    argv = ['--config', str(config), '--stage1-checkpoint', str(stage1),
            '--model-lock', str(root / 'lock.json'), '--data-root', str(root / 'processed'),
            '--train-labels', str(paths['train'][0]), '--val-labels', str(paths['validation'][0]),
            '--train-probes', str(root / 'train_probes.parquet'),
            '--val-probes', str(root / 'validation_probes.parquet'),
            '--train-outcomes', str(paths['train'][1]), '--val-outcomes', str(paths['validation'][1]),
            '--feature-cache-dir', str(root / 'cache'), '--device', 'cpu',
            '--out-dir', str(root / 'stage2')]
    return root, paths, stage1, argv


def test_cached_features_reuse_and_invalidate_on_input_change(categorical_case, monkeypatch):
    root, paths, first, _ = categorical_case
    runtime = estimator.DifficultyEstimator(embedding_model=Embedder(), classifier_checkpoint=first, device='cpu')
    kwargs = dict(labels_path=paths['validation'][0], probes_path=root / 'validation_probes.parquet',
                  data_root=root / 'processed', estimator=runtime, output_token_priors=runtime.output_token_priors,
                  max_probe_tokens=20, outcome_paths=[str(paths['validation'][1])],
                  feature_cache_dir=root / 'cache', stage1_checkpoint=first)
    real = probe_train._materialize_features
    result = probe_train._materialize_features_cached(**kwargs)
    monkeypatch.setattr(probe_train, '_materialize_features', lambda *a, **k: pytest.fail('cache missed'))
    cached = probe_train._materialize_features_cached(**kwargs)
    assert torch.equal(result[0], cached[0])
    frame = pd.read_parquet(kwargs['probes_path'])
    frame['mean_confidence'] = .7
    frame.to_parquet(kwargs['probes_path'])
    monkeypatch.setattr(probe_train, '_materialize_features', real)
    changed = probe_train._materialize_features_cached(**kwargs)
    assert not torch.equal(changed[0], cached[0])


def test_categorical_cli_loading_and_frozen_evaluation_agree(categorical_case, monkeypatch):
    root, paths, first, argv = categorical_case
    result = probe_train.run(probe_train.build_parser().parse_args(argv))
    second = root / 'stage2' / 'best.pt'
    runtime = estimator.DifficultyEstimator(embedding_model=Embedder(), classifier_checkpoint=first,
                                          stage2_checkpoint=second, device='cpu')
    assert runtime.stage2_classifier_type == 'categorical_probe_v1'
    saved = pd.read_parquet(root / 'stage2' / 'validation_predictions.parquet')
    features, _, _, _, _ = probe_train._materialize_features(
        paths['validation'][0], root / 'validation_probes.parquet', root / 'processed',
        runtime, runtime.output_token_priors, 20, [str(paths['validation'][1])])
    with torch.no_grad():
        probabilities = runtime.stage2_probabilities(runtime.stage2_classifier(features))
    assert np.allclose(probabilities, saved[[f'stage2_prob_{name}' for name in train.LABEL_NAMES]], atol=1e-6)
    class CachedProbe:
        model_id = 'probe-model'
        revision = 'rev'
        def probe(self, *a, **k):
            return dict(response='partial answer', input_tokens=20, output_tokens=4,
                        inference_latency_ms=12., mean_normalized_entropy=.3, mean_confidence=.6)
    original_policies = runtime.stage2_task_policies
    # Exercise the classifier path even if this tiny fixture has no guarded gain.
    runtime.stage2_task_policies = {name: dict(enabled=True, trigger_threshold=1.)
                                    for name in ['gsm8k', 'mbpp']}
    for i, row in saved.iterrows():
        dataset = row['dataset']
        samples = [json.loads(line) for line in (root / 'processed' / dataset / 'validation.jsonl').read_text().splitlines()]
        sample = next(s for s in samples if s['id'] == row['request_id'])
        actual, _, _, _ = runtime.estimate_stage2(
            build_task_prompt(dataset, sample), TaskType.MATH if dataset == 'gsm8k' else TaskType.CODE,
            20 + row['label_index'], 999, CachedProbe())
        for name, value in actual.items():
            assert value == pytest.approx(row[f'stage2_prob_{name}'], abs=1e-6)
    runtime.stage2_task_policies = original_policies
    def forbidden(*a, **k):
        pytest.fail('frozen test evaluation fitted a model or calibration')
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    monkeypatch.setattr(probe_train, 'fit_temperature', forbidden)
    monkeypatch.setattr(probe_train, 'calibrate_task_triggers', forbidden)
    evaluated = probe_train.run(probe_train.build_parser().parse_args([
        '--config', str(root / 'probe_config.yaml'), '--evaluate-only',
        '--stage1-checkpoint', str(first), '--stage2-checkpoint', str(second),
        '--model-lock', str(root / 'lock.json'), '--data-root', str(root / 'processed'),
        '--eval-labels', str(paths['test'][0]), '--eval-probes', str(root / 'test_probes.parquet'),
        '--eval-outcomes', str(paths['test'][1]), '--device', 'cpu', '--out-dir', str(root / 'test_output')]))
    assert evaluated['mode'] == 'frozen_test_evaluation'


def test_training_rejects_test_split_before_embedding(categorical_case, monkeypatch):
    root, paths, first, argv = categorical_case
    argv[argv.index('--train-labels') + 1] = str(paths['test'][0])
    monkeypatch.setattr(probe_train, '_load_stage1_estimator', lambda *a: pytest.fail('test leak reached encoder'))
    with pytest.raises(ValueError, match='train'):
        probe_train.run(probe_train.build_parser().parse_args(argv))
