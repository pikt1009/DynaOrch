import copy

import pytest
import torch

from tests.test_routing_replay import catalog, episode
from wmsched_llm.routing import train
from wmsched_llm.routing.grpo import GRPORouter
from wmsched_llm.routing.replay import RoutingEnvironment


def config():
    return dict(scoring_protocol='shared_quality_reward_v2', quality_weight=.5,
                joint_weight=1., latency_weight=.1, switch_weight=.05,
                risk_weight=0., forecast_weight=1., quality_ridge=1.)


def data():
    spec = catalog()
    spec['memory_budget_mb'] = 4000.
    ep = episode()
    ep['offered_load'] = .6
    return dict(catalog=spec, episodes={'train': [ep], 'validation': [copy.deepcopy(ep)]})


def test_shared_quality_fit_is_training_only_and_deduplicates_replay():
    original = data()
    fitted = train.fit_shared_quality(original, ridge=1.)
    changed = copy.deepcopy(original)
    changed['episodes']['validation'][0]['quality'].fill_(0)
    changed['episodes']['train'].append(copy.deepcopy(changed['episodes']['train'][0]))
    other = train.fit_shared_quality(changed, ridge=1.)
    assert fitted['unique_requests'] == 3
    assert torch.equal(fitted['weights']['gsm8k'], other['weights']['gsm8k'])
    assert torch.allclose(train.shared_quality(episode()['context'][0], 'gsm8k', fitted),
                          torch.tensor([2/3, 2/3]), atol=1e-5)


def test_shared_quality_uses_request_features_not_true_labels_or_queue():
    fitted = train.fit_shared_quality(data(), ridge=1.)
    state = episode()['context'][0].clone()
    first = train.shared_quality(state, 'gsm8k', fitted)
    state[:6] = 1000
    state[10:12] = 1000
    assert torch.equal(first, train.shared_quality(state, 'gsm8k', fitted))


def test_candidate_score_matches_reward_when_forecast_is_exact():
    forecasts = dict(quality=torch.tensor([1., 0.]), latency_s=torch.tensor([3., 6.]),
                     cvar_s=torch.tensor([3., 6.]), deadline_probability=torch.tensor([1., 0.]))
    switches = torch.tensor([.2, .3])
    scores = train.forecast_reward(forecasts, 5., switches, config())
    for i in range(2):
        record = dict(quality=float(forecasts['quality'][i]),
                      joint_satisfied=float(forecasts['quality'][i] * forecasts['deadline_probability'][i]),
                      latency_s=float(forecasts['latency_s'][i]), deadline_s=5., switch_s=float(switches[i]))
        assert float(scores[i]) == pytest.approx(train._reward(record, config()))


def test_stochastic_latency_cap_is_applied_before_particle_average():
    forecasts = dict(quality=torch.tensor([0.]), latency_s=torch.tensor([25.]),
        latency_samples_s=torch.tensor([[1., 49.]]), cvar_s=torch.tensor([49.]),
        deadline_probability=torch.tensor([.5]))
    score = train.forecast_reward(forecasts, 5., torch.zeros(1), config())
    assert score.item() == pytest.approx(-.21)


def test_probe_quality_keeps_the_training_feature_source():
    ds = data()
    ds['episodes']['train'][0]['context'][:, 12:] = torch.tensor([
        [.8, .05, .05, .05, .05], [.05, .8, .05, .05, .05], [.8, .05, .05, .05, .05]])
    fitted = train.fit_shared_quality(ds, ridge=1.)
    env = RoutingEnvironment(ds['episodes']['train'][0], ds['catalog'])
    initial = env.state()
    changed = initial.clone()
    changed[12:] = torch.tensor([1., 0., 0., 0., 0.])
    first = train._bias(env, initial, 'none', None, None, ds, config(), fitted)
    second = train._bias(env, changed, 'none', None, None, ds, config(), fitted)
    assert torch.equal(first, second)


def test_frozen_forecaster_keeps_stage1_features_after_probe():
    ds = data()
    env = RoutingEnvironment(ds['episodes']['train'][0], ds['catalog'])
    state = env.state()
    state[12:] = torch.tensor([1., 0., 0., 0., 0.])
    class Predictor:
        def predict(self, value, *, remaining_deadline_s):
            assert torch.equal(value[12:], ds['episodes']['train'][0]['context'][0, 12:])
            return dict(latency_s=torch.ones(2), cvar_s=torch.ones(2), deadline_probability=torch.ones(2))
    train._bias(env, state, 'world_model', Predictor(), None, ds, config(), train.fit_shared_quality(ds))


def test_static_anchor_selection_never_reads_validation_scores():
    original = data()
    chosen, report = train.static_reference(original, config())
    changed = copy.deepcopy(original)
    changed['episodes']['validation'][0]['quality'].fill_(0)
    other, _ = train.static_reference(changed, config())
    assert other == chosen
    assert report['selection_split'] == 'train'
    assert report['validation']['requests'] == 3


def test_exploration_distribution_matches_loss_and_preserves_mask():
    router = GRPORouter(state_dim=4, action_dim=3, hidden_dim=8)
    state, mask = torch.ones(2, 4), torch.tensor([[1., 1., 0.]] * 2)
    bias = torch.tensor([[50., -50., 0.]] * 2)
    logits = router(state, mask, logit_bias=bias, exploration_epsilon=.1)
    probs = logits.softmax(-1)
    assert probs[0, 1] >= .0499
    assert probs[0, 2] == 0
    actions = torch.tensor([0, 1])
    old = logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1).detach()
    losses = router.compute_loss(state, actions, mask, torch.tensor([1., 0.]),
                                 torch.zeros(2), old, logit_bias=bias, exploration_epsilon=.1)
    assert losses['reference_kl'].item() == pytest.approx(0., abs=1e-6)
    losses['total_loss'].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in router.policy_net.parameters())


def test_probe_block_reason_matches_gate_without_forcing_loading():
    env = RoutingEnvironment(episode(), catalog())
    assert env.probe_status() == 'not_resident'
    assert not env.maybe_probe()
    assert not env.probed
    env.step(0)
    assert env.probe_status() == 'device_busy'


def test_static_initialization_updates_reference_and_retains_exploration():
    router = GRPORouter(state_dim=4, action_dim=3, hidden_dim=8)
    train.initialize_from_static(router, 2)
    state, mask = torch.ones(1, 4), torch.ones(1, 3)
    assert int(router(state, mask).argmax(-1)) == 2
    assert torch.equal(router.policy_net(state), router.reference_net(state))
    assert (router(state, mask, exploration_epsilon=.1).softmax(-1) > 0).all()


def test_static_prior_does_not_override_deadline_forecast():
    router = GRPORouter(state_dim=4, action_dim=2, hidden_dim=8)
    train.initialize_from_static(router, 1)
    logits = router(torch.ones(1, 4), torch.ones(1, 2), logit_bias=torch.tensor([[1.2, .5]]))
    assert int(logits.argmax(-1)) == 0


def test_v2_bias_uses_same_quality_for_all_resource_controls():
    ds = data()
    fitted = train.fit_shared_quality(ds, ridge=1.)
    env = RoutingEnvironment(ds['episodes']['train'][0], ds['catalog'])
    state = env.state()

    class Predictor:
        def predict(self, state, *, remaining_deadline_s):
            return dict(quality=torch.tensor([0., 1.]), latency_s=torch.tensor([1.2, 2.3]),
                        cvar_s=torch.tensor([1.2, 2.3]), deadline_probability=torch.ones(2))

    wm = train._bias(env, state, 'world_model', Predictor(), None, ds, config(), fitted)
    profile = train._bias(env, state, 'none', None, None, ds, config(), fitted)
    assert torch.allclose(wm, profile, atol=1e-6)


def test_resource_correction_preserves_known_configuration_cost_and_particles():
    forecast = dict(latency_samples_s=torch.tensor([[1., 3.], [2., 4.]]),
                    latency_s=torch.tensor([2., 3.]), cvar_s=torch.tensor([3., 4.]))
    corrected = train.correct_latency_particles(forecast, torch.tensor([.1, 10.]), torch.tensor([2., 0.]), 5.)
    assert corrected['latency_samples_s'][0].min() >= 2.
    assert corrected['latency_samples_s'][1].mean() == pytest.approx(10.)
    assert corrected['deadline_probability'].tolist() == [1., 0.]


def test_particle_bounds_do_not_undo_corrected_mean():
    forecast = dict(latency_samples_s=torch.tensor([[1., 99.]]),
                    latency_s=torch.tensor([50.]), cvar_s=torch.tensor([99.]))
    corrected = train.correct_latency_particles(forecast, torch.tensor([1.]), torch.tensor([0.]), 5.)
    assert corrected['latency_s'].item() == pytest.approx(1.)
    assert corrected['latency_samples_s'].min() >= 0


def test_resource_correction_does_not_fit_validation_or_modify_world_model():
    from wmsched_llm.world_model.features import RunningNormalizer
    from wmsched_llm.world_model.rssm import RSSM
    model = RSSM(state_dim=17, observation_dim=17, action_dim=2, hidden_dim=8, latent_dim=3)
    before = copy.deepcopy(model.state_dict())
    ds = data()
    cfg = dict(seed=2026, resource_calibration_episodes=1, resource_ridge=10., particles=2)
    fit = train.fit_resource_correction(ds, model, RunningNormalizer(17), cfg, 0)
    ds['episodes']['validation'][0]['inference_s'].mul_(100)
    other = train.fit_resource_correction(ds, model, RunningNormalizer(17), cfg, 0)
    for method in ('world_model', 'linear'):
        assert torch.equal(fit[method]['weights'], other[method]['weights'])
    assert fit['audit']['candidate_targets'] == 6
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
