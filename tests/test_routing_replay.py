import copy

import numpy as np
import pytest
import torch

from wmsched_llm.routing.grpo import GRPORouter


def episode():
    context = torch.zeros(3, 17)
    context[:, 7:9] = .1
    context[:, 9] = 5
    context[:, 12:] = .2
    return dict(context=context, arrivals=torch.tensor([0., .1, 4., 8.], dtype=torch.float64),
        inference_s=torch.tensor([[1., 2.], [1., 2.], [1., 2.]]),
        quality=torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
        stage2_probabilities=torch.tensor([[.8, .05, .05, .05, .05]] * 3),
        probe_latency_s=torch.full((3,), .5),
        probe_eligible=torch.ones(3, dtype=torch.bool), request_ids=['x', 'y', 'z'], datasets=['gsm8k'] * 3)


def catalog():
    return dict(registry=['a', 'b'], memory_mb=torch.tensor([1000., 2000.]),
        mean_service_s=torch.tensor([1., 2.]), load_s=torch.tensor([.2, .3]),
        switch_s=torch.tensor([.2, .3]), memory_budget_mb=1500., probe_index=0,
        probe_budget_s=1., max_probe_fraction=.4)


def test_forecast_bias_is_used_in_behavior_and_loss():
    router = GRPORouter(state_dim=4, action_dim=2, hidden_dim=8)
    states, masks = torch.ones(2, 4), torch.ones(2, 2)
    bias = torch.tensor([[2., -2.], [2., -2.]])
    actions = torch.tensor([0, 1])
    logits = router(states, masks, logit_bias=bias)
    old = torch.log_softmax(logits, -1).gather(1, actions[:, None]).squeeze(1).detach()
    result = router.compute_loss(states, actions, masks, torch.tensor([1., 0.]),
                                 torch.zeros(2), old, logit_bias=bias)
    assert torch.isfinite(result['total_loss'])
    assert float(result['reference_kl'].detach()) == pytest.approx(0., abs=1e-6)
    assert not torch.allclose(logits, router(states, masks))


def test_shared_capacity_and_current_outcome_causality():
    from wmsched_llm.routing.replay import RoutingEnvironment
    spec = catalog()
    spec['memory_budget_mb'] = 4000.
    env = RoutingEnvironment(episode(), spec)
    first = env.state()
    changed = episode()
    changed['quality'][0] *= 0
    changed['inference_s'][0] *= 3
    other = RoutingEnvironment(changed, spec)
    assert torch.equal(first, other.state())
    original = env.step(0)
    other.step(0)
    assert torch.equal(env.state(), other.state())
    second = env.step(1)
    assert original['finish_s'] == pytest.approx(1.2)
    assert second['queue_s'] == pytest.approx(1.1)
    assert second['switch_s'] == pytest.approx(.3)
    assert second['latency_s'] == pytest.approx(3.4)


def test_memory_mask_and_counterfactual_branch_isolation():
    from wmsched_llm.routing.replay import RoutingEnvironment
    env = RoutingEnvironment(episode(), catalog())
    assert env.action_mask().tolist() == [True, False]
    with pytest.raises(ValueError):
        env.step(1)
    result = env.counterfactual(0)
    assert result['quality'] == 1
    assert env.cursor == 0 and not env.jobs


def test_probe_requires_idle_matching_resident_and_bills_latency():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep = episode()
    ep['arrivals'] = torch.tensor([0., 3., 4., 8.], dtype=torch.float64)
    spec = catalog()
    spec['max_probe_fraction'] = 1.
    env = RoutingEnvironment(ep, spec)
    assert not env.maybe_probe()
    env.step(0)
    assert env.maybe_probe()
    assert env.now == pytest.approx(3.5)
    assert torch.equal(env.state()[12:], ep['stage2_probabilities'][1])
    result = env.step(0)
    assert result['latency_s'] == pytest.approx(1.5)
    assert result['probe_s'] == pytest.approx(.5)
    busy = RoutingEnvironment(episode(), spec)
    busy.step(0)
    assert not busy.maybe_probe()


def test_group_reward_learning_does_not_update_frozen_forecaster():
    from wmsched_llm.routing.replay import ForecastAdapter
    from wmsched_llm.world_model.features import RunningNormalizer
    from wmsched_llm.world_model.rssm import RSSM
    model = RSSM(state_dim=17, observation_dim=17, action_dim=2, hidden_dim=8, latent_dim=3)
    before = copy.deepcopy(model.state_dict())
    predictor = ForecastAdapter(model, RunningNormalizer(17), particles=4, seed=2026)
    state = episode()['context'][0]
    forecast = predictor.predict(state)
    assert forecast['latency_s'].shape == (2,)
    assert not forecast['latency_s'].requires_grad
    assert all(torch.equal(before[k], model.state_dict()[k]) for k in before)
    predictor.commit(state, 0)
    predictor.observe(state + .01)
    assert predictor.h.abs().sum() > 0


def test_missing_candidate_scores_and_unfinished_feedback_are_rejected():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep = episode()
    ep['quality'][0, 0] = float('nan')
    with pytest.raises(ValueError):
        RoutingEnvironment(ep, catalog())
    env = RoutingEnvironment(episode(), catalog())
    with pytest.raises(RuntimeError):
        env.drain()


@pytest.fixture
def routing_case(tmp_path):
    import pandas as pd
    import yaml
    from tests.test_world_model_pipeline import replay_tables
    from wmsched_llm.world_model import prepare as wm_prepare, train as wm_train
    from wmsched_llm.world_model.replay import KEY, sha256
    from wmsched_llm.difficulty.probe_model import FEATURE_SCHEMA, ProbeCategoricalDifficultyClassifier
    outcomes, profiles, requests = replay_tables.__wrapped__()
    outcomes['model_id'] = outcomes.instance_key.map({'a': 'small', 'b': 'large'})
    outcomes['revision'], outcomes['quantization'] = 'rev', 'bf16'
    profiles.to_parquet(tmp_path / 'profiles.parquet')
    pd.DataFrame(dict(timestamp=np.arange(240, dtype=float))).to_parquet(tmp_path / 'trace.parquet')
    first = tmp_path / 'stage1.pt'
    torch.save(dict(output_token_priors={'gsm8k': 52, 'mbpp': 52}, length_normalization_max=2048), first)
    model = ProbeCategoricalDifficultyClassifier(1, hidden_dims=(8,), dropout=0)
    second = tmp_path / 'stage2.pt'
    torch.save(dict(stage1_sha256=sha256(first), classifier_type='categorical_probe_v1',
        model=model.state_dict(), embedding_dim=1, hidden_dims=[8], dropout=0,
        temperature=1., probe_protocol_hash='p', feature_schema=list(FEATURE_SCHEMA),
        feature_normalization='training_standardization_v1', label_names=['level_0', 'level_1', 'level_2', 'level_3', 'bot'],
        task_policies={name: dict(enabled=True, trigger_threshold=.9) for name in ('gsm8k', 'mbpp')}), second)
    cache = tmp_path / 'cache'
    cache.mkdir()
    config = dict(seed=2026, profiles=str(tmp_path/'profiles.parquet'), trace=str(tmp_path/'trace.parquet'),
        stage1_checkpoint=str(first), stage2_checkpoint=str(second), data_root=str(tmp_path/'processed'),
        difficulty_cache_dir=str(cache), trace_train_fraction=.7, sequence_length=4,
        train_episodes=3, validation_episodes=2, offered_load_levels=[.6, .9, 1.2],
        arrival_calibration='window_mean_v2', deadline_s=5., memory_budget_mb=32000.,
        epochs=1, batch_size=2, hidden_dim=8, latent_dim=3, beta=.01, learning_rate=.001, patience=2, cpu_threads=1)
    for phase in ('train', 'validation'):
        result = tmp_path / f'{phase}_outcomes.parquet'
        outcomes[outcomes.split == phase].to_parquet(result)
        labels = requests[requests.split == phase][KEY].copy()
        labels['label'] = 'level_0'
        labels_path, probes_path = tmp_path/f'{phase}_labels.parquet', tmp_path/f'{phase}_probes.parquet'
        labels.to_parquet(labels_path)
        labels[KEY].assign(protocol_hash='p', probe_latency_ms=500., probe_model_id='small', probe_revision='rev').to_parquet(probes_path)
        processed = []
        for name in ('gsm8k', 'mbpp'):
            directory = tmp_path/'processed'/name
            directory.mkdir(parents=True, exist_ok=True)
            path = directory/f'{phase}.jsonl'
            path.write_text('source benchmark prompts\n')
            processed.append(path)
        feature = torch.zeros(len(labels), 13)
        feature[:, 1:6] = .2
        feature[:, -3] = torch.tensor((labels.dataset == 'mbpp').to_numpy().astype(float))
        signature = dict(schema='probe_features_v1', feature_schema=list(FEATURE_SCHEMA),
            inputs=[sha256(p) for p in (labels_path, probes_path, first, result, *processed)],
            output_token_priors={'gsm8k': 52, 'mbpp': 52}, length_max=2048)
        torch.save(dict(signature=signature, values=[feature, torch.zeros(len(labels), dtype=torch.long),
            torch.ones(len(labels), 5)/5, torch.zeros(len(labels), dtype=torch.long), 'p']), cache/f'{phase}.pt')
        config[phase] = dict(outcomes=[str(result)], difficulty_labels=str(labels_path), difficulty_probes=str(probes_path))
    config_path = tmp_path/'wm.yaml'
    config_path.write_text(yaml.safe_dump(config))
    wm_prepare.run(wm_prepare.build_parser().parse_args(['--config', str(config_path), '--out-dir', str(tmp_path/'wm-data')]))
    wm_train.run(wm_train.build_parser().parse_args(['--config', str(config_path), '--dataset', str(tmp_path/'wm-data/replay.pt'), '--out-dir', str(tmp_path/'wm-run')]))
    route_config = dict(world_model_dataset=str(tmp_path/'wm-data/replay.pt'),
        world_model_checkpoint=str(tmp_path/'wm-run/best.pt'), epochs=1, episodes_per_epoch=1,
        update_epochs=2, group_size=4, particles=2, hidden_dim=8, learning_rate=.001,
        clip_ratio=.2, kl_coef=.01, patience=3, risk_weight=.2, forecast_weight=1.,
        probe_budget_s=1., max_probe_fraction=.4, quality_weight=.5, joint_weight=1.,
        latency_weight=.1, switch_weight=.05, cpu_threads=1, seed=2026)
    path = tmp_path/'routing.yaml'
    path.write_text(yaml.safe_dump(route_config))
    return path


def test_prepare_train_and_frozen_reload(routing_case, tmp_path, monkeypatch):
    from wmsched_llm.routing import prepare, train
    config = str(routing_case)
    prepared = tmp_path/'routing-data'
    report = prepare.run(prepare.build_parser().parse_args(['--config', config, '--out-dir', str(prepared)]))
    assert report['candidates'] == 2
    assert report['train_episodes'] == 3
    data = str(prepared/'routing.pt')
    args = ['--config', config, '--dataset', data, '--device', 'cpu', '--methods', 'world_model']
    training = train.run(train.build_parser().parse_args(args + ['--out-dir', str(tmp_path/'policy')]))
    assert training['results']['world_model']['validation']['requests'] == 8
    def forbidden(*args, **kwargs):
        pytest.fail('Frozen policy evaluation must not optimize')
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    frozen = train.run(train.build_parser().parse_args(args + ['--evaluate-only',
        '--checkpoint', str(tmp_path/'policy/world_model/best.pt'), '--out-dir', str(tmp_path/'evaluated')]))
    assert frozen['weights_updated'] is False
    before = dict(training['results']['world_model']['validation'])
    after = dict(frozen['results']['world_model']['validation'])
    before.pop('mean_decision_compute_ms')
    after.pop('mean_decision_compute_ms')
    assert after == before


def test_control_methods_share_replay_and_frozen_models(routing_case, tmp_path):
    from wmsched_llm.routing import prepare, train
    config = str(routing_case)
    prepared = tmp_path/'control-data'
    prepare.run(prepare.build_parser().parse_args(['--config', config, '--out-dir', str(prepared)]))
    result = train.run(train.build_parser().parse_args(['--config', config,
        '--dataset', str(prepared/'routing.pt'), '--out-dir', str(tmp_path/'controls'), '--device', 'cpu']))
    assert set(result['results']) == {'world_model', 'linear', 'none'}
    assert all(row['validation']['requests'] == 8 for row in result['results'].values())
    assert result['results']['none']['validation']['forecast_changed_action_rate'] == 0


def test_forecast_bias_and_all_masked_rows_are_validated():
    router = GRPORouter(state_dim=4, action_dim=2, hidden_dim=8)
    with pytest.raises(ValueError):
        router(torch.ones(1, 4), torch.zeros(1, 2))
    with pytest.raises(ValueError):
        router(torch.ones(1, 4), torch.ones(1, 2), logit_bias=torch.full((1, 2), float('nan')))


def test_drain_advances_to_feedback_time():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep = episode()
    ep['inference_s'] *= 20
    env = RoutingEnvironment(ep, catalog())
    while not env.done:
        env.step(0)
    env.drain()
    assert env.now >= env.records[-1]['finish_s']


def test_probe_budget_ignores_memory_forbidden_fast_candidate():
    from wmsched_llm.routing.replay import RoutingEnvironment
    ep, spec = episode(), catalog()
    ep['arrivals'] = torch.tensor([0., 3., 4., 8.], dtype=torch.float64)
    ep['context'][:, 9] = 1.5
    ep['probe_latency_s'][:] = 1.
    spec['mean_service_s'][1] = .1
    spec['max_probe_fraction'] = 1.
    env = RoutingEnvironment(ep, spec)
    env.step(0)
    assert not env.maybe_probe()


def test_prepare_binds_manifest_to_exact_anchor(routing_case, tmp_path):
    import json
    import yaml
    from pathlib import Path
    from wmsched_llm.routing import prepare
    config = yaml.safe_load(routing_case.read_text())
    path = Path(config['world_model_dataset']).parent/'manifest.json'
    manifest = json.loads(path.read_text())
    for entry in manifest['outputs']:
        if Path(entry['path']).name == 'replay.pt':
            entry['sha256'] = '0' * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='manifest.*replay'):
        prepare.run(prepare.build_parser().parse_args(['--config', str(routing_case), '--validate-only']))


def test_corrected_protocol_trains_and_frozen_reload_reproduces(routing_case, tmp_path, monkeypatch):
    import yaml
    from wmsched_llm.routing import prepare, train
    config = yaml.safe_load(routing_case.read_text())
    config.update(scoring_protocol='shared_quality_reward_v2', quality_ridge=1.,
                  exploration_epsilon=.1, initialization='train_static', resource_calibration_episodes=2, resource_ridge=10.)
    routing_case.write_text(yaml.safe_dump(config))
    prepare.run(prepare.build_parser().parse_args(['--config', str(routing_case),
                                                 '--out-dir', str(tmp_path/'v2-data')]))
    args = ['--config', str(routing_case), '--dataset', str(tmp_path/'v2-data/routing.pt'),
            '--device', 'cpu', '--methods', 'world_model', 'linear', 'none']
    trained = train.run(train.build_parser().parse_args(args + ['--out-dir', str(tmp_path/'v2-run')]))
    assert trained['scoring_protocol'] == 'shared_quality_reward_v2'
    assert trained['static_reference']['selection_split'] == 'train'
    for result in trained['results'].values():
        metrics = result['validation']
        assert sum(metrics['action_counts'].values()) == metrics['requests']
        assert sum(metrics['probe_gate_counts'].values()) == metrics['requests']
    def forbidden(*args, **kwargs):
        pytest.fail('Frozen V2 evaluation must not refit shared quality or optimize')
    monkeypatch.setattr(train, 'fit_shared_quality', forbidden)
    monkeypatch.setattr(train, 'fit_resource_correction', forbidden)
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    frozen = train.run(train.build_parser().parse_args(args + ['--evaluate-only',
        '--checkpoint', str(tmp_path/'v2-run/world_model/best.pt'), '--out-dir', str(tmp_path/'v2-check')]))
    before, after = [dict(report['results']['world_model']['validation']) for report in (trained, frozen)]
    before.pop('mean_decision_compute_ms')
    after.pop('mean_decision_compute_ms')
    assert after == before
