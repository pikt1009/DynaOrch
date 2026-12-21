import copy
import json

import pytest
import torch
import yaml

from tests.test_multinode_residual import prepared
from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments


def test_oracle_quality_ceiling_proves_infeasibility_without_deadline_claims():
    from wmsched_llm.multinode.feasibility import quality_feasibility
    data = prepared()
    for ep in data['episodes']['validation']:
        ep['quality'].zero_()
    reference = dict(targets={'gsm8k': .5}, frequencies={'gsm8k': 1.}, counts={'gsm8k': 3})
    report = quality_feasibility(data, reference)
    task = report['validation']['gsm8k']
    assert task['oracle_correct'] == 0
    assert task['required_correct'] > 0
    assert task['impossible']
    assert not report['ready_for_training']
    assert report['oracle_is_executable_policy'] is False
    assert report['latency_constraints_ignored'] is True


def test_oracle_respects_authorization_and_counts_rejected_requests():
    from wmsched_llm.multinode.feasibility import quality_feasibility
    data = prepared()
    for ep in data['episodes']['validation']:
        ep['allowed_nodes'] = [[] for _ in ep['datasets']]
        ep['quality'].fill_(1.)
    report = quality_feasibility(data)
    task = report['validation']['gsm8k']
    assert task['samples'] > 0
    assert task['oracle_correct'] == 0
    assert task['no_legal_dispatch'] == task['samples']
    assert not report['ready_for_training']


def test_possible_upper_bound_is_not_a_guarantee_and_audit_is_read_only():
    from wmsched_llm.multinode.feasibility import quality_feasibility
    data = prepared()
    before = copy.deepcopy(data)
    for ep in data['episodes']['validation']:
        ep['quality'].fill_(1.)
    labels = [ep['quality'].clone() for ep in data['episodes']['validation']]
    result = quality_feasibility(data)
    assert result['ready_for_training']
    assert result['validation']['gsm8k']['status'] == 'not_ruled_out'
    assert result['reference'] == quality_feasibility(before)['reference']
    assert all(torch.equal(ep['quality'], expected) for ep, expected in zip(data['episodes']['validation'], labels))


def test_required_correct_uses_the_same_float_tolerance_as_quality_acceptance():
    from wmsched_llm.multinode.feasibility import quality_feasibility
    data = prepared()
    for ep in data['episodes']['validation']:
        assert len(ep['datasets']) == 3
        ep['quality'].zero_()
        ep['quality'][:2] = 1.
    reference = dict(targets={'gsm8k': 2/3+5e-13}, frequencies={'gsm8k': 1.}, counts={'gsm8k': 3})
    result = quality_feasibility(data, reference)
    assert result['validation']['gsm8k']['required_correct'] == 2
    assert not result['validation']['gsm8k']['impossible']


def test_same_stream_reference_measures_frozen_policy_not_validation_training():
    from wmsched_llm.multinode.service_quality import same_stream_quality_reference, fit_quality_reference
    from wmsched_llm.multinode.feasibility import quality_feasibility
    data = prepared()
    training_reference = fit_quality_reference(data)
    original = same_stream_quality_reference(data)
    for ep in data['episodes']['validation']:
        ep['quality'].zero_()
    changed = same_stream_quality_reference(data)
    assert changed['policy_sha256'] == original['policy_sha256']
    assert changed['selection_split'] == 'train'
    assert changed['measurement_split'] == 'validation'
    assert all(value == 0. for value in changed['targets'].values())
    assert fit_quality_reference(data) == training_reference
    assert quality_feasibility(data, training_reference, evaluation_reference=changed)['ready_for_training']


def test_impossible_quality_stops_before_predictor_or_gpu_load(tmp_path, predictor_case, monkeypatch):
    import wmsched_llm.multinode.routing as routing
    common, _ = arguments(tmp_path, predictor_case)
    path = tmp_path/'data.pt'
    data = torch.load(path, weights_only=True)
    for ep in data['episodes']['validation']:
        ep['quality'].zero_()
    torch.save(data, path)
    config = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg['quality_constraint'] = True
    config.write_text(yaml.safe_dump(cfg))
    def forbidden(*args, **kwargs):
        raise AssertionError('Predictor must not load when quality is mathematically impossible')
    monkeypatch.setattr(routing, '_bundle', forbidden)
    with pytest.raises(ValueError, match='unattainable|impossible'):
        routing.run(routing.build_parser().parse_args(common+['--out-dir', str(tmp_path/'blocked')]))
    proof = json.loads((tmp_path/'blocked/quality_feasibility.json').read_text())
    assert not proof['ready_for_training']
