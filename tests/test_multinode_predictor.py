import copy

import pytest
import torch

from tests.test_multinode_residual import prepared


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def predictor_case(tmp_path):
    from wmsched_llm.multinode.residual import PROTOCOL, ResidualForecaster, pack_batch, fit_normalization
    data = prepared()
    batch = pack_batch(data, 'train')
    torch.manual_seed(13)
    cfg = dict(feature_dim=batch['features'].shape[-1], feedback_dim=batch['feedback'].shape[-1],
               kind='rssm', hidden_dim=8, latent_dim=3, residual_scale_s=5., history_mode='carry')
    model = ResidualForecaster(**cfg)
    torch.nn.init.normal_(model.head[-1].weight, std=.03)
    normalization = fit_normalization(batch)
    binding = dict(dataset_sha256='fixture-data', contract_hash=data['contract_hash'],
        state_names=data['state_names'], actions=data['actions'],
        quality_anchor='unique_training_task_candidate_prevalence',
        prediction_protocol='prior_mean_then_assimilate_telemetry_v1')
    saved = dict(protocol=PROTOCOL, binding=binding, model_config=cfg, model=model.state_dict(),
                 normalization=normalization, config=dict(data['config'], capacity_match_mlp=False))
    path = tmp_path/'predictor.pt'
    torch.save(saved, path)
    return data, model, normalization, path


@pytest.mark.parametrize('kind,history', [('rssm', 'carry'), ('rssm', 'reset'), ('mlp', 'carry')])
def test_incremental_steps_match_full_factual_sequence(kind, history):
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch, fit_normalization
    batch = pack_batch(prepared(), 'train')
    norm = fit_normalization(batch)
    torch.manual_seed(13)
    model = ResidualForecaster(batch['features'].shape[-1], batch['feedback'].shape[-1],
                               kind=kind, hidden_dim=8, latent_dim=3, history_mode=history)
    torch.nn.init.normal_(model.head[-1].weight, std=.03)
    expected = model(batch, norm)
    h = batch['features'].new_zeros(len(batch['features']), model.hidden_dim)
    z = batch['features'].new_zeros(len(batch['features']), model.latent_dim)
    rows = []
    for t in range(batch['features'].shape[1]):
        single = {key: value[:, t] for key, value in batch.items()}
        prior = model.prior_step(single, norm, h, z)
        rows.append(prior['predictions']['latency_s'])
        h = prior['h']
        z = model.posterior_step(h, single['feedback'], norm)['z']
    assert torch.allclose(torch.stack(rows, 1), expected['latency_s'], atol=2e-6, rtol=1e-6)


def test_candidate_predictions_do_not_mutate_history_and_only_commit_selected(predictor_case):
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.session import MultiNodeSession
    data, _, _, path = predictor_case
    predictor = FrozenNodePredictor(data, 'fixture-data', path, 'cpu')
    session = MultiNodeSession(data['episodes']['validation'][0], data['catalog'], data['nodes'], data['config'])
    session.begin_decision()
    h, z = predictor.h.clone(), predictor.z.clone()
    first, second = predictor.predict(session), predictor.predict(session)
    assert torch.equal(first['latency_s'], second['latency_s'])
    assert torch.equal(predictor.h, h) and torch.equal(predictor.z, z)
    action = int(session.mask().nonzero()[0])
    session.step(action)
    predictor.commit(action, session.feedback())
    assert not torch.equal(predictor.h, h)
    with pytest.raises(RuntimeError, match='pending|prediction'):
        predictor.commit(action, session.feedback())
    predictor.reset()
    assert predictor.h.eq(0).all() and predictor.z.eq(0).all()


def test_current_unobserved_labels_cannot_change_candidate_predictions(predictor_case):
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.session import MultiNodeSession
    data, _, _, path = predictor_case
    ep = data['episodes']['validation'][0]
    other = copy.deepcopy(ep)
    other['quality'][0] = 0.
    other['inference_s'][0] *= 100.
    outputs = []
    for episode in (ep, other):
        session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
        session.begin_decision()
        predictor = FrozenNodePredictor(data, 'fixture-data', path, 'cpu')
        outputs.append(predictor.predict(session))
    assert torch.equal(outputs[0]['latency_s'], outputs[1]['latency_s'])
    assert torch.equal(outputs[0]['quality_prob'], outputs[1]['quality_prob'])


def test_predictor_rejects_wrong_binding_and_bad_normalization(predictor_case, tmp_path):
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    data, _, _, path = predictor_case
    with pytest.raises(ValueError, match='binding|hash|contract'):
        FrozenNodePredictor(data, 'other-data', path, 'cpu')
    saved = torch.load(path, weights_only=True)
    saved['normalization']['features_std'][0] = 0.
    bad = tmp_path/'bad.pt'
    torch.save(saved, bad)
    with pytest.raises(ValueError, match='normalization'):
        FrozenNodePredictor(data, 'fixture-data', bad, 'cpu')


def test_adapter_matches_teacher_batches_before_probe_and_before_final_drain(predictor_case):
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.residual import pack_batch
    from wmsched_llm.multinode.session import MultiNodeSession
    data, model, norm, path = predictor_case
    expected = model(pack_batch(data, 'validation'), norm)['latency_s'][0, :, 0]
    session = MultiNodeSession(data['episodes']['validation'][0], data['catalog'], data['nodes'], data['config'])
    predictor = FrozenNodePredictor(data, 'fixture-data', path, 'cpu')
    observed = []
    for t in range(len(expected)):
        session.begin_decision()
        forecasts = predictor.predict(session)
        action = int(data['batches']['validation']['action'][0, t].argmax())
        observed.append(forecasts['latency_s'][action])
        session.step(action)
        feedback = session.feedback()
        assert torch.equal(feedback, data['batches']['validation']['observation'][0, t])
        predictor.commit(action, feedback)
    assert torch.allclose(torch.stack(observed), expected, atol=2e-6, rtol=1e-6)
    before_drain = session.env.now
    session.env.drain()
    assert session.env.now >= before_drain
