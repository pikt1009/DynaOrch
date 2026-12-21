import copy

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments


def test_teacher_score_bias_preserves_argmax_and_has_no_answer_input():
    from wmsched_llm.multinode.routing import quality_teacher_scores, teacher_score_bias
    forecast = dict(latency_s=torch.tensor([1., 3., .2]), quality_prob=torch.tensor([.2, .8, 0.]),
                    deadline_probability=torch.tensor([.9, .4, 1.]))
    state = dict(multipliers={'gsm8k': 64.}, reference=dict(frequencies={'gsm8k': .25}),
                 training_quality=dict(satisfied=True))
    allowed = torch.tensor([True, True, False])
    scores = quality_teacher_scores(forecast, 5., 'gsm8k', state)
    bias = teacher_score_bias(forecast, 5., allowed, 'gsm8k', state)
    assert int(bias.masked_fill(~allowed, -torch.inf).argmax()) == int(scores.masked_fill(~allowed, -torch.inf).argmax())
    assert bias[~allowed].eq(0).all()
    assert 'quality' not in teacher_score_bias.__code__.co_varnames
    with pytest.raises(ValueError, match='TRAIN|teacher|prior'):
        teacher_score_bias(forecast, 5., allowed, 'gsm8k', dict(state, training_quality=dict(satisfied=False)))


def test_teacher_prior_replaces_behavior_cloning_and_matches_teacher(tmp_path, predictor_case):
    import wmsched_llm.multinode.routing as routing
    common, _ = arguments(tmp_path, predictor_case)
    path = tmp_path/'routing.yaml'
    config = yaml.safe_load(path.read_text())
    config.update(quality_constraint=True, quality_evaluation_reference='same_stream',
        quality_training_reference='same_stream', warmstart_teacher='quality_constrained',
        teacher_quality_source='world_model', teacher_score_prior=True, warmstart_epochs=0,
        teacher_quality_calibration_rounds=8, epochs=1, update_epochs=2)
    path.write_text(yaml.safe_dump(config))
    combined = copy.deepcopy(config)
    combined['warmstart_epochs'] = 2
    combined['warmstart_learning_rate'] = .01
    combined['warmstart_batch_size'] = 3
    path.write_text(yaml.safe_dump(combined))
    with pytest.raises(ValueError, match='behavior cloning|warmstart|teacher score prior'):
        routing.run(routing.build_parser().parse_args(common+['--out-dir', str(tmp_path/'both')]))
    path.write_text(yaml.safe_dump(config))
    report = routing.run(routing.build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert report['initialization']['protocol'] == routing.TEACHER_SCORE_PRIOR_PROTOCOL
    assert report['initialization']['behavior_cloning'] is False
    assert report['warmstart_training_quality']['satisfied']
    assert report['training_diagnostics']['optimizer_steps'] > 0
    assert report['binding']['teacher_score_prior_protocol'] == routing.TEACHER_SCORE_PRIOR_PROTOCOL
    initial = torch.load(tmp_path/'trained/initialization.pt', weights_only=True)
    assert torch.count_nonzero(initial['router']['policy_net.4.weight']) == 0
    assert torch.count_nonzero(initial['router']['policy_net.4.bias']) == 0
    frozen = routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/initialization.pt'), '--out-dir', str(tmp_path/'prior_frozen')]))
    data = torch.load(tmp_path/'data.pt', weights_only=True)
    checkpoint = routing._predictor_path(initial['config']['world_model_checkpoint'], tmp_path/'data.pt')
    teacher = routing._control_rows(data, data['episodes']['validation'], initial['config'],
        risk_models={key: routing.LatencyRisk.from_state(value) for key, value in initial['latency_risk_state'].items()}
        if initial['config'].get('latency_risk', False) else None,
        teacher_quality_state=initial['teacher_quality_calibration'],
        teacher_predictor_bundle=routing._bundle(data, routing.sha256(tmp_path/'data.pt'),
            checkpoint, 'cpu', initial['config']['method']))
    assert [row['joint_action'] for row in teacher] == [
        int(action) for action in __import__('pandas').read_parquet(tmp_path/'prior_frozen/validation_decisions.parquet').joint_action]
    changed = copy.deepcopy(data)
    for episode in changed['episodes']['validation']:
        episode['quality'] = 1-episode['quality']
    changed_teacher = routing._control_rows(changed, changed['episodes']['validation'], initial['config'],
        teacher_quality_state=initial['teacher_quality_calibration'],
        teacher_predictor_bundle=routing._bundle(changed, routing.sha256(tmp_path/'data.pt'),
            checkpoint, 'cpu', initial['config']['method']))
    assert [row['joint_action'] for row in changed_teacher] == [row['joint_action'] for row in teacher]
    tampered = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    tampered['binding'].pop('teacher_score_prior_protocol')
    torch.save(tampered, tmp_path/'unbound.pt')
    with pytest.raises(ValueError, match='binding|teacher|prior'):
        routing.run(routing.build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'unbound.pt'), '--out-dir', str(tmp_path/'unbound')]))
