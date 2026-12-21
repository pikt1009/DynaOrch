import copy

import pytest
import torch
import yaml

from tests.test_multinode_routing import setup
from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


def test_warmstart_teacher_uses_only_training_causal_inputs():
    from wmsched_llm.multinode.routing import teacher_batch
    data, norm, _, cfg = setup()
    before = teacher_batch(data, None, norm, cfg, method='analytic')
    changed = copy.deepcopy(data)
    changed['episodes']['validation'][0]['quality'][:] = 0.
    changed['episodes']['validation'][0]['inference_s'] *= 100.
    after = teacher_batch(changed, None, norm, cfg, method='analytic')
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert len(before['actions']) == 3
    assert before['action_masks'].gather(1, before['actions'][:, None]).eq(1).all()


def test_distillation_reduces_teacher_loss_and_synchronizes_reference():
    from wmsched_llm.multinode.routing import teacher_batch, warmstart_policy
    data, norm, router, cfg = setup()
    batch = teacher_batch(data, None, norm, cfg, method='analytic')
    cfg.update(warmstart_epochs=20, warmstart_learning_rate=.01, warmstart_batch_size=3, seed=2026)
    report = warmstart_policy(router, batch, cfg)
    assert report['teacher_final_loss'] < report['teacher_initial_loss']
    assert report['teacher_samples'] == 3
    assert all(torch.equal(value, router.reference_net.state_dict()[key])
               for key, value in router.policy_net.state_dict().items())
    assert all(not p.requires_grad for p in router.reference_net.parameters())


def test_warmstart_is_reported_separately_and_frozen_roundtrip(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    conf = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(conf.read_text())
    cfg.update(warmstart_epochs=3, warmstart_learning_rate=.003, warmstart_batch_size=3, epochs=1)
    conf.write_text(yaml.safe_dump(cfg))
    report = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'warm')]))
    assert report['initialization']['protocol'] == 'train_only_analytic_teacher_v1'
    assert report['initialization']['teacher_samples'] == 3
    assert report['warmstart_only_validation'] == report['initial_validation']
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'warm/best.pt'), '--out-dir', str(tmp_path/'warm-frozen')]))
    assert frozen['initialization'] == report['initialization']
    initial = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'warm/initialization.pt'), '--out-dir', str(tmp_path/'warm-initial')]))
    for key, value in report['warmstart_only_validation'].items():
        if key != 'mean_decision_compute_ms':
            assert initial['validation'][key] == value
    assert initial['best_epoch'] == 0
    assert initial['weights_updated'] is False
