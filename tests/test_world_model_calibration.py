import copy

import numpy as np
import pandas as pd
import pytest
import torch

from wmsched_llm.world_model import replay, train
from wmsched_llm.world_model.features import RunningNormalizer
from wmsched_llm.world_model.rssm import RSSM
from tests.test_world_model_pipeline import replay_tables


def test_window_calibration_preserves_bursts_and_controls_mean_load():
    raw = np.array([100., 100., 101., 101., 104.])
    for load in (.6, .9, 1.2):
        arrivals = replay.calibrate_arrivals(raw, service_s=8., offered_load=load)
        assert arrivals[0] == 0
        assert np.array_equal(np.diff(arrivals) == 0, np.diff(raw) == 0)
        assert 8. / np.diff(arrivals).mean() == pytest.approx(load)
        assert np.diff(arrivals)[3] / np.diff(arrivals)[1] == pytest.approx(3.)
    with pytest.raises(ValueError, match='positive span'):
        replay.calibrate_arrivals(np.zeros(5), service_s=8., offered_load=.6)


def test_replay_reports_realized_load_and_keeps_temporal_partitions(replay_tables):
    outcomes, profiles, requests = replay_tables
    config = dict(seed=2026, trace_train_fraction=.7, sequence_length=4,
                  train_episodes=6, validation_episodes=3, offered_load_levels=[.6, .9, 1.2],
                  deadline_s=5., memory_budget_mb=32000., arrival_calibration='window_mean_v2')
    timestamps = np.cumsum(np.resize([0., 1., 0., 4., 0., 2.], 240))
    dataset, audit = replay.create_replay_dataset(
        train_outcomes=outcomes[outcomes.split == 'train'], val_outcomes=outcomes[outcomes.split == 'validation'],
        train_requests=requests[requests.split == 'train'], val_requests=requests[requests.split == 'validation'],
        profiles=profiles, trace=pd.DataFrame(dict(timestamp=timestamps)), config=config)
    assert dataset['workload_calibration']['method'] == 'window_mean_v2'
    assert np.allclose(audit.nominal_load_check, audit.offered_load)
    assert audit.realized_load.gt(0).all()
    assert not set(audit[audit.replay_split == 'train'].trace_row).intersection(
        audit[audit.replay_split == 'validation'].trace_row)


def simple_dataset():
    generator = torch.Generator().manual_seed(8)
    state = torch.rand(4, 6, len(replay.STATE_NAMES), generator=generator)
    action = torch.nn.functional.one_hot(torch.randint(2, (4, 6), generator=generator), 2).float()
    latency = torch.log1p(2 + state[:, :, :1] * 3)
    batch = dict(state=state, action=action, baseline_latency=torch.ones(4, 6, 1),
                 latency=latency, quality=torch.ones(4, 6, 1))
    return dict(batches={'train': batch, 'validation': copy.deepcopy(batch)},
                registry=['a', 'b'], quality_baseline={'gsm8k': {'a': .5, 'b': .5}, 'mbpp': {'a': .5, 'b': .5}})


def test_linear_baseline_fits_training_only():
    from wmsched_llm.world_model.diagnostics import fit_linear_baseline, linear_latency
    dataset = simple_dataset()
    fitted = fit_linear_baseline(dataset)
    changed = copy.deepcopy(dataset)
    changed['batches']['validation']['latency'] += 100
    changed['batches']['validation']['quality'] *= 0
    fitted_other = fit_linear_baseline(changed)
    assert all(torch.equal(fitted[k], fitted_other[k]) for k in fitted)
    predictions = linear_latency(dataset['batches']['validation'], fitted)
    assert (predictions - torch.expm1(dataset['batches']['validation']['latency'])).abs().mean() < .05


def test_open_loop_does_not_accept_future_observations_or_change_normalization(monkeypatch):
    from wmsched_llm.world_model.diagnostics import forecast_open_loop
    torch.manual_seed(7)
    model = RSSM(state_dim=17, observation_dim=17, action_dim=2, hidden_dim=8, latent_dim=3)
    state = torch.ones(3, 17)
    normalizer = RunningNormalizer(17)
    before = normalizer.mean.clone()
    actions = torch.nn.functional.one_hot(torch.zeros(3, 5, dtype=torch.long), 2).float()
    observed_states = []
    forward = model.forward
    def capture(h, z, action, current, *args, **kwargs):
        assert not args and kwargs.get('o') is None
        observed_states.append(current.clone())
        return forward(h, z, action, current, **kwargs)
    monkeypatch.setattr(model, 'forward', capture)
    results = forecast_open_loop(model, state, torch.zeros(3, 8), torch.zeros(3, 3),
                                 actions, normalizer, seed=7)
    assert results['latency'].shape == (3, 5, 1)
    assert torch.equal(normalizer.mean, before)
    assert all(torch.isfinite(value).all() for value in results.values())
    assert all(torch.equal(current[:, 4:11], state[:, 4:11]) for current in observed_states)
    assert all(torch.equal(current[:, 12:], state[:, 12:]) for current in observed_states)


def test_window_calibration_rejects_invalid_parameters():
    for raw, service, load in [(np.array([1., 0.]), 1., 1.), (np.arange(4.), 0., 1.),
                                (np.arange(4.), 1., 0.), (np.array([0., np.nan]), 1., 1.)]:
        with pytest.raises(ValueError):
            replay.calibrate_arrivals(raw, service_s=service, offered_load=load)


def test_tail_metrics_use_overloaded_count_for_false_negatives():
    from wmsched_llm.world_model.diagnostics import latency_metrics
    values = latency_metrics(torch.tensor([10., 20., 5.]), torch.tensor([20., 30., 5.]), torch.tensor(15.))
    assert values['deadline_miss_rate'] == pytest.approx(1 / 3)
    assert values['deadline_false_negative_rate'] == pytest.approx(1 / 2)


def test_open_loop_horizons_have_no_terminal_padding():
    from wmsched_llm.world_model.diagnostics import evaluate_open_loop
    dataset = simple_dataset()
    batch = dataset['batches']['validation']
    batch.update(observation=batch['state'].clone(), queue_state=torch.zeros(4, 6, 1),
                 resource_state=torch.zeros(4, 6, 3), constraint_violation=torch.zeros(4, 6, 1))
    model = RSSM(state_dim=17, observation_dim=17, action_dim=2, hidden_dim=8, latent_dim=3)
    report = evaluate_open_loop(model, batch, RunningNormalizer(17), horizons=(1, 3, 5))
    assert report['1']['samples'] == 24
    assert report['3']['samples'] == 16
    assert report['5']['samples'] == 8
    with pytest.raises(ValueError):
        evaluate_open_loop(model, batch, RunningNormalizer(17), horizons=(7,))


def test_diagnostic_cli_validates_checkpoint_and_audit(tmp_path):
    from wmsched_llm.world_model import diagnose
    from wmsched_llm.world_model.replay import sha256
    import hashlib
    import json
    dataset = simple_dataset()
    batch = dataset['batches']['validation']
    for phase in ('train', 'validation'):
        b = dataset['batches'][phase]
        b.update(observation=b['state'].clone(), queue_state=torch.zeros(4, 6, 1),
                 resource_state=torch.zeros(4, 6, 3), constraint_violation=torch.zeros(4, 6, 1))
        b['state'][:, :, replay.STATE_NAMES.index('deadline_s')] = 15
    dataset.update(schema=replay.SCHEMA, state_names=replay.STATE_NAMES, provenance={'queue': 'single_device_fifo_replay'},
                   config={'deadline_s': 15})
    dataset_path = tmp_path / 'replay.pt'
    torch.save(dataset, dataset_path)
    model = RSSM(state_dim=17, observation_dim=17, action_dim=2, hidden_dim=8, latent_dim=3, beta=.01)
    normalizer = RunningNormalizer(17).fit(dataset['batches']['train']['state'].reshape(-1, 17))
    checkpoint = dict(training_protocol='recurrent_prior_supervision_v1', model=model.state_dict(),
        model_config={key: getattr(model, key) for key in ('state_dim', 'hidden_dim', 'latent_dim', 'action_dim', 'observation_dim', 'beta')},
        normalizer=normalizer.state_dict(), seed=7, metadata=dict(dataset_sha256=sha256(dataset_path),
        state_names=replay.STATE_NAMES, candidate_registry_hash=hashlib.sha256(json.dumps(dataset['registry'], separators=(',', ':')).encode()).hexdigest()))
    checkpoint_path = tmp_path / 'best.pt'
    torch.save(checkpoint, checkpoint_path)
    rows = pd.DataFrame(dict(episode=np.repeat(np.arange(4), 6), step=np.tile(np.arange(6), 4),
        replay_split='validation', offered_load=.6, dataset='gsm8k',
        instance_key=np.array(dataset['registry'])[batch['action'].argmax(-1).numpy().ravel()],
        total_latency_s=torch.expm1(batch['latency']).numpy().ravel(),
        strict_quality=batch['quality'].numpy().ravel()))
    audit_path = tmp_path / 'transitions.parquet'
    rows.to_parquet(audit_path)
    args = diagnose.build_parser().parse_args(['--dataset', str(dataset_path), '--transitions', str(audit_path),
        '--checkpoint', str(checkpoint_path), '--out-dir', str(tmp_path / 'checked'), '--horizons', '1', '3'])
    report = diagnose.run(args)
    assert report['weights_updated'] is False
    assert report['groups']['all']['samples'] == 24
    assert set(report['open_loop']['horizons']) == {'1', '3'}
    with pytest.raises(FileExistsError):
        diagnose.run(args)
    args.out_dir = str(tmp_path / 'bad-audit')
    rows.loc[0, 'strict_quality'] = 0
    rows.to_parquet(audit_path)
    with pytest.raises(ValueError, match='Audit'):
        diagnose.run(args)
