import copy

import pandas as pd
import pytest
import torch
import yaml

from tests.test_grpo_service_quality import constraint
from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments
from tests.test_multinode_residual import prepared


def paired_constraint():
    from wmsched_llm.multinode.service_quality import QualityConstraint
    return QualityConstraint(constraint().reference, initial=1., learning_rate=1.,
                             maximum=10., training_reference='same_stream')


def test_reference_policy_has_zero_paired_deficit_even_on_a_hard_cohort():
    c = paired_constraint()
    rows = [dict(dataset='mbpp', quality=0., reference_quality=0.) for _ in range(5)]
    assert c.adjustment(rows) == 0.
    c.update(rows)
    assert c.multipliers == {'gsm8k': 1., 'mbpp': 1.}
    # Legacy absolute-floor diagnostics must remain available and unchanged.
    legacy = constraint()
    legacy.update(rows)
    assert legacy.multipliers['mbpp'] == 1.75


def test_paired_duals_use_actual_losses_and_gains_with_fixed_task_weights():
    c = paired_constraint()
    rows = [dict(dataset='gsm8k', quality=0., reference_quality=1.),
            dict(dataset='mbpp', quality=1., reference_quality=0.)]
    assert c.adjustment(rows) == pytest.approx((-1/.8+1/.2)/2)
    c.update(rows)
    assert c.multipliers == {'gsm8k': 2., 'mbpp': 0.}
    restored = type(c).from_state(c.state())
    assert restored.state() == c.state()
    assert restored.adjustment(rows) == c.adjustment(rows)
    for bad in (None, .5, float('nan')):
        with pytest.raises(ValueError, match='reference'):
            restored.update([dict(dataset='gsm8k', quality=1., reference_quality=bad)])


def test_paired_reference_is_train_only_and_selected_without_current_gold():
    from wmsched_llm.multinode.service_quality import paired_training_reference
    data = prepared()
    ep = data['episodes']['train'][0]
    before = paired_training_reference(data, ep)
    altered = copy.deepcopy(data)
    altered_ep = altered['episodes']['train'][0]
    altered_ep['quality'] = 1-altered_ep['quality']
    altered['episodes']['validation'][0]['quality'].zero_()
    after = paired_training_reference(altered, altered_ep)
    assert [r['reference_action'] for r in before] == [r['reference_action'] for r in after]
    for a, b in zip(before, after):
        if data['actions'][a['reference_action']]['kind'] != 'reject':
            assert a['reference_quality'] == 1-b['reference_quality']
    with pytest.raises(ValueError, match='TRAIN'):
        paired_training_reference(data, data['episodes']['validation'][0])


def test_paired_training_roundtrip_keeps_gold_out_of_validation_features(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import build_parser, run
    common, _ = arguments(tmp_path, predictor_case)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(quality_constraint=True, quality_evaluation_reference='same_stream',
               quality_training_reference='same_stream', credit_assignment='return_to_go')
    config.write_text(yaml.safe_dump(cfg))
    report = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'trained')]))
    assert report['binding']['quality_training_protocol'] == 'train_paired_quality_first_feedback_v1'
    assert report['training_quality_constraint']['training_reference'] == 'same_stream'
    decisions = pd.read_parquet(tmp_path/'trained/validation_decisions.parquet')
    assert 'reference_quality' not in decisions
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['quality_constraint'] == report['quality_constraint']
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    saved['quality_state']['training_reference'] = 'training_absolute'
    torch.save(saved, tmp_path/'tampered.pt')
    with pytest.raises(ValueError, match='quality|binding'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'tampered.pt'), '--out-dir', str(tmp_path/'tampered')]))
