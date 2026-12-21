import copy

import pytest
import torch
import yaml

from tests.test_multinode_residual import prepared
from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments


def test_quality_reference_is_training_only_and_rejects_count_as_failures():
    from wmsched_llm.multinode.service_quality import fit_quality_reference
    data = prepared()
    before = fit_quality_reference(data)
    changed = copy.deepcopy(data)
    changed['episodes']['validation'][0]['quality'].zero_()
    assert fit_quality_reference(changed) == before
    refused = copy.deepcopy(data)
    for ep in refused['episodes']['train']:
        ep['allowed_nodes'] = [[] for _ in ep['datasets']]
    result = fit_quality_reference(refused)
    assert sum(result['counts'].values()) == sum(len(ep['datasets']) for ep in data['episodes']['train'])
    assert all(x == 0 for x in result['targets'].values())


def constraint():
    from wmsched_llm.multinode.service_quality import QualityConstraint
    reference = dict(targets={'gsm8k': .9, 'mbpp': .75}, frequencies={'gsm8k': .8, 'mbpp': .2},
                     counts={'gsm8k': 80, 'mbpp': 20}, protocol='training_quality_first_reference_v1')
    return QualityConstraint(reference, initial=1., learning_rate=1., maximum=10.)


def test_reference_respects_private_request_trust_intersection():
    from wmsched_llm.multinode.service_quality import fit_quality_reference
    data = prepared()
    for ep in data['episodes']['train']:
        ep['private_requests'] = [True for _ in ep['datasets']]
        ep['allowed_nodes'] = [['left', 'right'] for _ in ep['datasets']]
        ep['quality'][:, 0] = 0.
        ep['quality'][:, 1] = 1.
    for task in data['quality_baseline']:
        data['quality_baseline'][task] = [0., 1., 0.]
    assert all(value == 0. for value in fit_quality_reference(data)['targets'].values())


def test_per_task_quality_cannot_be_hidden_by_the_majority_task():
    c = constraint()
    rows = [dict(dataset='gsm8k', quality=1.) for _ in range(100)]
    rows += [dict(dataset='mbpp', quality=0.)]
    report = c.evaluate(rows)
    assert report['per_task']['gsm8k']['satisfied']
    assert not report['per_task']['mbpp']['satisfied']
    assert not report['satisfied']
    assert not c.evaluate(rows[:-1])['satisfied']


def test_dual_updates_use_task_deficits_and_missing_tasks_do_not_update():
    c = constraint()
    c.update([dict(dataset='gsm8k', quality=1.), dict(dataset='mbpp', quality=0.)])
    assert c.multipliers == pytest.approx({'gsm8k': .9, 'mbpp': 1.75})
    c.update([dict(dataset='gsm8k', quality=0.)])
    assert c.multipliers['mbpp'] == 1.75


def test_quality_return_uses_fixed_training_task_frequency():
    c = constraint()
    rows = [dict(dataset='gsm8k', quality=1.), dict(dataset='mbpp', quality=0.)]
    assert c.adjustment(rows) == pytest.approx(((1-.9)/.8 + (0-.75)/.2)/2)
    feasible = [dict(dataset='gsm8k', quality=1.), dict(dataset='mbpp', quality=1.)]
    assert c.rank(feasible, .1) > c.rank(rows, 100.)


def test_latency_risk_state_roundtrip():
    from wmsched_llm.multinode.latency_risk import LatencyRisk
    model = LatencyRisk({(0, 0): torch.tensor([1., -2., 3.])}, reject_index=1)
    restored = LatencyRisk.from_state(model.state())
    assert restored.state() == model.state()


def test_risk_probability_enters_policy_feature_and_expected_reward():
    from wmsched_llm.multinode.routing import _risk_forecast, _score, policy_features
    from wmsched_llm.multinode.latency_risk import LatencyRisk
    from wmsched_llm.world_model.features import RunningNormalizer
    forecast = dict(latency_s=torch.tensor([5., 0.]), quality_prob=torch.tensor([.8, 0.]),
                    constraint_prob=torch.tensor([0., 1.]))
    risk = LatencyRisk({(0, 0): torch.tensor([-2., 0., 5., 8.])}, reject_index=1)
    corrected = _risk_forecast(forecast, 'gsm8k', 6., dict(current=risk, analytic=risk))
    assert corrected['deadline_probability'][0] == .5
    assert _score(corrected, 6.)[0] < _score(forecast, 6.)[0]
    state = torch.ones(42)
    state[9] = 6.
    normalizer = RunningNormalizer(42)
    normalizer.fit(torch.stack([state, state+1]))
    features = policy_features(state, corrected, normalizer, method='rssm')
    assert features[0, 44] == pytest.approx(.6)


def test_constrained_risk_grpo_roundtrip_and_initialization(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import build_parser, run
    common, _ = arguments(tmp_path, predictor_case)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(latency_risk=True, quality_constraint=True, warmstart_teacher='quality_first',
               quality_evaluation_reference='same_stream',
               warmstart_epochs=2, warmstart_learning_rate=.003, warmstart_batch_size=3)
    config.write_text(yaml.safe_dump(cfg))
    report = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert report['quality_constraint']['protocol'] == 'per_task_quality_lagrangian_v1'
    assert report['quality_constraint']['reference']['selection_split'] == 'train'
    assert report['quality_constraint']['reference']['measurement_split'] == 'validation'
    assert report['training_quality_constraint']['reference']['protocol'] == 'training_quality_first_reference_v1'
    assert report['initialization']['protocol'] == 'train_only_quality_first_teacher_v1'
    assert report['binding']['latency_risk_protocol'] == 'train_task_action_latency_residual_ecdf_v1'
    assert report['training_diagnostics']['optimizer_steps'] > 0
    assert set(report['warmstart_only_quality_constraint']['per_task']) == set(
        report['quality_constraint']['reference']['targets'])
    assert report['predictor_weights_updated'] is False
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['quality_constraint'] == report['quality_constraint']
    assert frozen['warmstart_only_quality_constraint'] == report['warmstart_only_quality_constraint']
    initial = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/initialization.pt'), '--out-dir', str(tmp_path/'initial_frozen')]))
    assert initial['quality_constraint']['per_task'] == report['warmstart_only_quality_constraint']['per_task']
    for key, value in report['validation'].items():
        if key != 'mean_decision_compute_ms':
            assert frozen['validation'][key] == value
    with pytest.raises(ValueError, match='risk|quality|frozen|conflict'):
        run(build_parser().parse_args(common+['--evaluate-only', '--disable-latency-risk',
            '--checkpoint', str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'invalid')]))


def test_absolute_frozen_checkpoint_cannot_replace_bound_training_floors(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import build_parser, run
    common, _ = arguments(tmp_path, predictor_case)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(quality_constraint=True)
    config.write_text(yaml.safe_dump(cfg))
    report = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    for task in saved['evaluation_quality_state']['reference']['targets']:
        saved['evaluation_quality_state']['reference']['targets'][task] = 0.
    torch.save(saved, tmp_path/'altered.pt')
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'altered.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['quality_constraint']['reference'] == report['quality_constraint']['reference']
