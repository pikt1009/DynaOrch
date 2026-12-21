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


def test_value_prior_is_expected_reward_and_masks_are_not_relaxed():
    from wmsched_llm.multinode.routing import forecast_value, candidate_bias
    forecast = dict(latency_s=torch.tensor([2., 8., 0.]),
                    quality_prob=torch.tensor([.8, .9, 0.]),
                    constraint_prob=torch.tensor([.3, .6, 1.]))
    assert forecast_value(forecast, 10.).tolist() == pytest.approx([1.08, .77, 0.])
    allowed = torch.tensor([True, True, False])
    bias = candidate_bias(forecast, 10., allowed, dict(forecast_bias_scale=1.), method='rssm')
    assert bias[0] > bias[1]
    assert bias[2] == 0
    assert candidate_bias(forecast, 10., allowed, dict(forecast_bias_scale=1.), method='none') is None


def test_value_bias_is_used_by_sampling_and_grpo_reference(monkeypatch):
    import wmsched_llm.multinode.routing as routing
    data, norm, router, cfg = setup()
    cfg.update(forecast_bias_scale=1.)
    with torch.no_grad():
        for p in router.policy_net.parameters():
            p.zero_()
        router.reference_net.load_state_dict(router.policy_net.state_dict())
    rows, batch = routing.collect_groups(router, data, data['episodes']['train'], None, norm, cfg,
        method='analytic', seed=2026, enable_probe=False)
    assert 'logit_bias' in batch
    with torch.no_grad():
        logits = router(batch['states'], batch['action_masks'], logit_bias=batch['logit_bias'],
                        exploration_epsilon=cfg['exploration_epsilon'])
        logp = logits.log_softmax(-1).gather(1, batch['actions'][:, None]).flatten()
    assert torch.allclose(logp, batch['old_log_probs'])
    loss = router.compute_loss(**batch, exploration_epsilon=cfg['exploration_epsilon'])
    assert float(loss['reference_kl']) == pytest.approx(0., abs=1e-7)


def test_value_prior_training_freeze_and_protocol_binding(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    config_path = tmp_path/'routing.yaml'
    config = yaml.safe_load(config_path.read_text())
    config.update(forecast_bias_scale=1., epochs=1)
    config_path.write_text(yaml.safe_dump(config))
    result = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'value')]))
    assert result['binding']['value_prior_protocol'] == 'expected_joint_quality_latency_v1'
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'value/best.pt'), '--out-dir', str(tmp_path/'value-frozen')]))
    assert frozen['validation']['joint_satisfaction_rate'] == result['validation']['joint_satisfaction_rate']
    with pytest.raises(ValueError, match='conflict'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'value/best.pt'), '--forecast-bias-scale', '2', '--out-dir', str(tmp_path/'bad')]))
