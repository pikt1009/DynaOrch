import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tests.test_difficulty_hierarchical import training_case, Embedder
from wmsched_llm.difficulty import estimator, train
from wmsched_llm.schemas import TaskType


@pytest.fixture
def multilabel_case(training_case):
    root, paths, argv = training_case
    config_path = root / 'config.yaml'
    config = yaml.safe_load(config_path.read_text())
    config.update(classifier_type='multilabel', loss_type='multi_label_hierarchical',
                  class_weighting='none', multilabel_loss_weight=1.0, epochs=1)
    config_path.write_text(yaml.safe_dump(config))
    patterns = [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]]
    for label_path, _ in paths.values():
        frame = pd.read_parquet(label_path)
        values = np.array([patterns[train.LABEL_NAMES.index(label)] for label in frame.label])
        for level in range(4):
            frame[f'passed_level_{level}'] = values[:, level]
        frame['is_bot'] = frame.label == 'bot'
        frame.to_parquet(label_path)
    return root, paths, argv


def test_multilabel_probabilities_keep_successes_independent():
    logits = torch.tensor([[3., 1., 0., -1., -2., 2., -2., 2., -2.]])
    classes = estimator.multilabel_logits_to_class_probabilities(logits, 1.3)
    successes = estimator.multilabel_success_probabilities(logits)
    assert classes.shape == (1, 5)
    assert torch.allclose(classes.sum(1), torch.ones(1))
    assert successes[0, 0] > .5 and successes[0, 2] > .5
    assert successes[0, 1] < .5 and successes[0, 3] < .5
    changed = logits.clone()
    changed[:, 5:] *= -1
    assert torch.equal(classes, estimator.multilabel_logits_to_class_probabilities(changed, 1.3))
    assert np.allclose(classes, train._class_probabilities(logits.numpy(), 1.3, 'multilabel'))


def test_all_bot_examples_supervise_auxiliary_failures():
    logits = torch.zeros(3, 9, requires_grad=True)
    loss = train.multi_label_hierarchical_loss(
        logits, torch.full((3,), 4), torch.zeros(3, 4), torch.ones(4), torch.ones(2))
    loss.backward()
    assert torch.equal(logits.grad[:, :4], torch.zeros(3, 4))
    assert (logits.grad[:, 4] < 0).all()
    assert (logits.grad[:, 5:] > 0).all()


@pytest.mark.parametrize('corruption', ['missing', 'nan', 'fractional', 'contradiction', 'bot'])
def test_bad_multilabel_targets_fail_before_embedding(multilabel_case, monkeypatch, corruption):
    root, paths, argv = multilabel_case
    label_path = paths['train'][0]
    frame = pd.read_parquet(label_path)
    if corruption == 'missing':
        frame = frame.drop(columns=['passed_level_2'])
    elif corruption == 'nan':
        frame.loc[0, 'passed_level_2'] = np.nan
    elif corruption == 'fractional':
        frame['passed_level_2'] = frame['passed_level_2'].astype(float)
        frame.loc[0, 'passed_level_2'] = .5
    elif corruption == 'contradiction':
        frame.loc[0, 'passed_level_0'] = 0
    else:
        frame.loc[0, 'is_bot'] = True
    frame.to_parquet(label_path)
    monkeypatch.setattr(Embedder, 'encode', lambda *a, **k: pytest.fail('invalid targets reached embedding'))
    with pytest.raises(ValueError, match='[Mm]ultilabel'):
        train.run_training(train.build_parser().parse_args(argv))


def test_training_loading_frozen_evaluation_and_runtime_agree(multilabel_case, monkeypatch):
    root, paths, argv = multilabel_case
    output = train.run_training(train.build_parser().parse_args(argv))
    state = torch.load(output / 'best.pt', weights_only=False)
    assert state['classifier_type'] == 'multilabel'
    assert state['multilabel_schema'] == 'difficulty5_success4_v1'
    assert np.load(output / 'validation_logits.npy').shape == (10, 9)
    assert state['training_weights']['auxiliary_weighting'] == 'unweighted_binary_cross_entropy'
    runtime = estimator.DifficultyEstimator(embedding_model=Embedder(),
                                          classifier_checkpoint=output / 'best.pt', device='cpu')
    def forbidden(*args, **kwargs):
        pytest.fail('frozen evaluation must not train or calibrate')
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    monkeypatch.setattr(train, 'fit_temperature', forbidden)
    eval_args = train.build_parser().parse_args([
        '--evaluate-only', '--checkpoint', str(output / 'best.pt'),
        '--eval-labels', str(paths['test'][0]), '--eval-outcomes', str(paths['test'][1]),
        '--model-lock', str(root / 'lock.json'), '--data-root', str(root / 'processed'),
        '--device', 'cpu', '--out-dir', str(root / 'evaluation')])
    evaluated = train.run_evaluation(eval_args)
    from wmsched_llm.evaluation.generate_outcomes import build_task_prompt
    for directory, split in [(output, 'validation'), (evaluated, 'test')]:
        frame = pd.read_parquet(directory / 'predictions.parquet')
        report = json.loads((directory / 'metrics.json').read_text())
        assert set(report['multilabel']['per_dataset']) == {'gsm8k', 'mbpp'}
        assert all('ordinary_severe_cap_satisfied' in item for item in report['per_dataset'].values())
        for row in frame.to_dict('records'):
            dataset = row['dataset']
            samples = [json.loads(line) for line in (root / 'processed' / dataset / f'{split}.jsonl').read_text().splitlines()]
            sample = next(s for s in samples if s['id'] == row['request_id'])
            result = runtime.estimate(build_task_prompt(dataset, sample),
                                      TaskType.MATH if dataset == 'gsm8k' else TaskType.CODE,
                                      20 + train.LABEL_NAMES.index(row['label']), 999)
            assert result['predicted_level'] == row['predicted_label']
            for name, value in result['probabilities'].items():
                assert value == pytest.approx(row[f'prob_{name}'], abs=1e-6)
            for k, value in enumerate(result['stage1_reference_success_probabilities']):
                assert value == pytest.approx(row[f'raw_success_probability_level_{k}'], abs=1e-6)
    with pytest.raises(FileExistsError):
        train.run_evaluation(eval_args)


def test_multilabel_checkpoint_rejects_missing_schema(multilabel_case):
    root, paths, argv = multilabel_case
    output = train.run_training(train.build_parser().parse_args(argv))
    state = torch.load(output / 'best.pt', weights_only=False)
    del state['multilabel_schema']
    torch.save(state, output / 'invalid.pt')
    with pytest.raises(ValueError, match='schema'):
        estimator.DifficultyEstimator(embedding_model=Embedder(),
                                      classifier_checkpoint=output / 'invalid.pt', device='cpu')


def test_old_five_head_multilabel_config_is_rejected_before_embedding(multilabel_case, monkeypatch):
    root, _, argv = multilabel_case
    path = root / 'config.yaml'
    config = yaml.safe_load(path.read_text())
    config['classifier_type'] = 'hierarchical'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(Embedder, 'encode', lambda *a, **k: pytest.fail('invalid config reached embedding'))
    with pytest.raises(ValueError, match='Multilabel loss requires'):
        train.run_training(train.build_parser().parse_args(argv))


def test_multilabel_materialized_probe_features_keep_stage1_probabilities(multilabel_case):
    from wmsched_llm.difficulty.probe_train import _materialize_features, _audit_stage1

    root, paths, argv = multilabel_case
    output = train.run_training(train.build_parser().parse_args(argv))
    runtime = estimator.DifficultyEstimator(embedding_model=Embedder(),
                                          classifier_checkpoint=output / 'best.pt', device='cpu')
    probes = pd.read_parquet(paths['validation'][0])[train.RECORD_KEY].copy()
    probes['protocol_hash'] = 'fixed-protocol'
    probes['probe_prefix'] = 'small model partial answer'
    probes['output_tokens'] = 4
    probes['mean_normalized_entropy'] = .3
    probes['mean_confidence'] = .6
    path = root / 'probes.parquet'
    probes.to_parquet(path)
    _, truth, probabilities, predictions, _ = _materialize_features(
        paths['validation'][0], path, root / 'processed', runtime,
        runtime.output_token_priors, 20, [str(paths['validation'][1])])
    saved = pd.read_parquet(output / 'predictions.parquet')
    assert np.allclose(probabilities, saved[[f'prob_{name}' for name in train.LABEL_NAMES]], atol=1e-6)
    assert np.array_equal(predictions, saved.predicted_index)
    assert _audit_stage1(truth, predictions, output / 'metrics.json')['baseline_matches_reference']
