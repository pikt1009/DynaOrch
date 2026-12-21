import copy

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing import setup
from tests.test_multinode_routing_training import arguments


def teacher_case():
    data, _, _, config = setup()
    config.update(enable_probe=False, quality_dual_initial=1., quality_dual_maximum=100.,
                  teacher_quality_calibration_rounds=8)
    for ep in data['episodes']['train']:
        ep['private_requests'] = [False]*len(ep['datasets'])
        ep['allowed_nodes'] = [['left', 'right'] for _ in ep['datasets']]
        ep['quality'][:, 0] = 0.
        ep['quality'][:, 1] = 1.
        ep['context'][:, 9] = 4.
        ep['arrivals'] = torch.tensor([0., 100., 200., 300.], dtype=torch.float64)
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [.6, .9, 0.]
    return data, config


def test_teacher_scores_use_the_same_task_weight_as_quality_returns():
    from wmsched_llm.multinode.routing import quality_teacher_scores, _score
    prediction = dict(latency_s=torch.tensor([1., 8., 0.]),
                      quality_prob=torch.tensor([.6, .9, 0.]))
    state = dict(multipliers={'gsm8k': 4.}, reference=dict(frequencies={'gsm8k': .8}))
    scores = quality_teacher_scores(prediction, 5., 'gsm8k', state)
    assert torch.allclose(scores, _score(prediction, 5.)+4./.8*prediction['quality_prob'])
    assert scores.argmax() == 1


def test_calibration_uses_train_only_and_reaches_quality_reference():
    from wmsched_llm.multinode.routing import calibrate_quality_teacher
    data, config = teacher_case()
    result = calibrate_quality_teacher(data, config)
    assert result['selection_split'] == 'train'
    assert result['training_quality']['satisfied']
    assert result['multipliers']['gsm8k'] > 1.
    assert not result['history'][0]['training_quality']['satisfied']
    changed = copy.deepcopy(data)
    changed['episodes']['validation'][0]['quality'].zero_()
    changed['episodes']['validation'][0]['inference_s'] *= 1000.
    assert calibrate_quality_teacher(changed, config) == result


def test_calibration_reports_exhausted_budget_without_relaxing_quality():
    from wmsched_llm.multinode.routing import calibrate_quality_teacher
    data, config = teacher_case()
    config['teacher_quality_calibration_rounds'] = 1
    result = calibrate_quality_teacher(data, config)
    assert not result['training_quality']['satisfied']
    assert len(result['history']) == 1
    assert result['reference']['targets']['gsm8k'] == 1.


def test_quality_teacher_is_bound_and_frozen_without_refitting(tmp_path, predictor_case, monkeypatch):
    import wmsched_llm.multinode.routing as routing
    common, _ = arguments(tmp_path, predictor_case)
    path = tmp_path/'routing.yaml'
    config = yaml.safe_load(path.read_text())
    config.update(quality_constraint=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', warmstart_teacher='quality_constrained',
        teacher_quality_source='world_model',
        teacher_quality_calibration_rounds=8, warmstart_epochs=40,
        warmstart_learning_rate=.01, warmstart_batch_size=3, epochs=1)
    path.write_text(yaml.safe_dump(config))
    report = routing.run(routing.build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert report['initialization']['protocol'] == 'train_only_quality_constrained_teacher_v1'
    assert report['warmstart_training_quality']['satisfied']
    state = report['teacher_quality_calibration']
    assert state['training_quality']['satisfied']
    assert state['prediction_source'] == 'world_model'
    assert state['predictor_sha256'] == report['binding']['world_model_sha256']
    assert report['binding']['quality_teacher_state_sha256']
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    assert saved['initial_quality_state']['multipliers'] == state['multipliers']

    def forbidden(*args, **kwargs):
        pytest.fail('Frozen evaluation must not refit teacher quality weights')
    monkeypatch.setattr(routing, 'calibrate_quality_teacher', forbidden)
    frozen = routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['quality_constraint'] == report['quality_constraint']
    assert frozen['teacher_quality_calibration'] == state
    mismatched = copy.deepcopy(saved)
    mismatched['config']['teacher_quality_source'] = 'prior'
    torch.save(mismatched, tmp_path/'wrong-source.pt')
    with pytest.raises(ValueError, match='source|binding|teacher|Teacher'):
        routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'wrong-source.pt'), '--out-dir', str(tmp_path/'wrong-source')]))
    saved['teacher_quality_calibration']['multipliers']['gsm8k'] += 1.
    torch.save(saved, tmp_path/'tampered.pt')
    with pytest.raises(ValueError, match='binding|teacher'):
        routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'tampered.pt'), '--out-dir', str(tmp_path/'tampered')]))


def test_failed_teacher_calibration_stops_before_cuda_or_predictor(tmp_path, predictor_case, monkeypatch):
    import wmsched_llm.multinode.routing as routing
    common, _ = arguments(tmp_path, predictor_case)
    data, _ = teacher_case()
    torch.save(data, tmp_path/'data.pt')
    path = tmp_path/'routing.yaml'
    config = yaml.safe_load(path.read_text())
    config.update(quality_constraint=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', warmstart_teacher='quality_constrained',
        teacher_quality_calibration_rounds=1, warmstart_epochs=1,
        warmstart_learning_rate=.01, warmstart_batch_size=3)
    path.write_text(yaml.safe_dump(config))

    def forbidden(*args, **kwargs):
        pytest.fail('Failed TRAIN calibration must stop before predictor or CUDA setup')
    monkeypatch.setattr(routing, '_bundle', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    with pytest.raises(ValueError, match='calibration failed'):
        routing.run(routing.build_parser().parse_args(common+['--device', 'cuda',
            '--out-dir', str(tmp_path/'failed')]))
    assert (tmp_path/'failed/teacher_quality_calibration.json').is_file()
    assert not (tmp_path/'failed/best.pt').exists()


def test_conditional_teacher_requires_its_frozen_predictor():
    from wmsched_llm.multinode.routing import calibrate_quality_teacher
    data, config = teacher_case()
    config['teacher_quality_source'] = 'world_model'
    with pytest.raises(ValueError, match='predictor'):
        calibrate_quality_teacher(data, config)


def test_teacher_action_targets_use_conditional_forecast_not_just_its_metadata():
    from wmsched_llm.multinode.routing import analytic_forecast, teacher_batch
    from wmsched_llm.world_model.features import RunningNormalizer
    data, config = teacher_case()
    config.update(method='rssm', warmstart_teacher='quality_constrained')
    normalizer = RunningNormalizer(len(data['state_names'])).fit(data['batches']['train']['state'].reshape(-1, len(data['state_names'])))

    class ConditionalBundle:
        def fork(self):
            return type(self)()

        def predict(self, session):
            prediction = analytic_forecast(session, data)
            prediction['quality_prob'] = torch.tensor([0., 1., 0.])
            prediction['constraint_prob'] = 1-prediction['quality_prob']
            return prediction

        def commit(self, action, feedback):
            assert torch.isfinite(feedback).all()

    state = dict(multipliers={'gsm8k': 0.}, reference=dict(frequencies={'gsm8k': 1.}),
                 training_quality=dict(satisfied=True))
    prior = teacher_batch(data, ConditionalBundle(), normalizer, config, method='rssm',
                          teacher_quality_state=dict(state, prediction_source='prior'))
    conditional = teacher_batch(data, ConditionalBundle(), normalizer, config, method='rssm',
                          teacher_quality_state=dict(state, prediction_source='world_model'))
    assert prior['actions'].tolist() == [0, 0, 0]
    assert conditional['actions'].tolist() == [1, 1, 1]


def test_prior_teacher_keeps_learned_latency_residuals_separate(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import build_parser, run
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.latency_risk import fit_latency_risk
    from wmsched_llm.world_model.replay import sha256
    common, predictor = arguments(tmp_path, predictor_case)
    path = tmp_path/'routing.yaml'
    config = yaml.safe_load(path.read_text())
    config.update(quality_constraint=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', warmstart_teacher='quality_constrained',
        teacher_quality_source='prior', latency_risk=True,
        warmstart_epochs=40, warmstart_learning_rate=.01, warmstart_batch_size=3, epochs=1)
    path.write_text(yaml.safe_dump(config))
    run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    bundle = FrozenNodePredictor(data, sha256(tmp_path/'data.pt'), predictor, 'cpu')
    correct = fit_latency_risk(data, bundle).state()
    assert saved['latency_risk_state']['current'] == correct
    assert saved['latency_risk_state']['analytic'] != correct


def test_actual_bad_student_fails_train_gate_before_grpo(tmp_path, predictor_case, monkeypatch):
    import wmsched_llm.multinode.routing as routing
    from wmsched_llm.world_model.replay import sha256
    common, predictor = arguments(tmp_path, predictor_case)
    data, _ = teacher_case()
    torch.save(data, tmp_path/'data.pt')
    bundle = torch.load(predictor, weights_only=True)
    bundle['binding']['dataset_sha256'] = sha256(tmp_path/'data.pt')
    torch.save(bundle, predictor)
    path = tmp_path/'routing.yaml'
    config = yaml.safe_load(path.read_text())
    config.update(quality_constraint=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', warmstart_teacher='quality_constrained',
        teacher_quality_calibration_rounds=8, warmstart_epochs=1,
        warmstart_learning_rate=.01, warmstart_batch_size=3)
    path.write_text(yaml.safe_dump(config))

    def bad_student(router, batch, config):
        with torch.no_grad():
            for parameter in router.policy_net.parameters():
                parameter.zero_()
            router.policy_net[-1].bias[0] = 20.
        router.reference_net.load_state_dict(router.policy_net.state_dict())
        return dict(protocol='train_only_quality_constrained_teacher_v1')

    def forbidden(*args, **kwargs):
        pytest.fail('Failed actual TRAIN student must not enter GRPO')
    monkeypatch.setattr(routing, 'warmstart_policy', bad_student)
    monkeypatch.setattr(routing, 'collect_groups', forbidden)
    with pytest.raises(ValueError, match='Actual warmstart policy fails TRAIN quality gate'):
        routing.run(routing.build_parser().parse_args(common+['--out-dir', str(tmp_path/'failed')]))
    assert (tmp_path/'failed/warmstart_training_quality.json').is_file()
    assert not (tmp_path/'failed/best.pt').exists()
