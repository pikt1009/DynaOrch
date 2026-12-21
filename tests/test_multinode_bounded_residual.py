import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_routing_training import arguments
from wmsched_llm.routing.grpo import GRPORouter


def test_residual_is_bounded_so_value_prior_cannot_be_arbitrarily_overwritten():
    router = GRPORouter(4, 2, hidden_dim=8, residual_scale=.1)
    with torch.no_grad():
        router.policy_net[-1].weight.zero_()
        router.policy_net[-1].bias.copy_(torch.tensor([100., -100.]))
        router.reference_net.load_state_dict(router.policy_net.state_dict())
    state, mask = torch.zeros(1, 4), torch.ones(1, 2)
    residual = router(state, mask)
    assert residual.abs().max() <= .1
    bias = torch.tensor([[-.3, .3]])
    logits = router(state, mask, logit_bias=bias)
    assert int(logits.argmax()) == 1
    mask[:, 1] = 0
    assert int(router(state, mask, logit_bias=bias).argmax()) == 0


def test_bounded_behavior_and_reference_kl_are_identical_before_update():
    router = GRPORouter(4, 2, hidden_dim=8, residual_scale=.1)
    states, masks = torch.ones(2, 4), torch.ones(2, 2)
    bias, actions = torch.tensor([[.2, -.2], [-.3, .3]]), torch.tensor([0, 1])
    old = router(states, masks, logit_bias=bias, exploration_epsilon=.1).log_softmax(-1).gather(1, actions[:, None]).flatten().detach()
    result = router.compute_loss(states, actions, masks, torch.tensor([1., 0.]), torch.zeros(2), old,
                                 logit_bias=bias, exploration_epsilon=.1)
    assert float(result['reference_kl']) == pytest.approx(0., abs=1e-7)
    result['total_loss'].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in router.policy_net.parameters())


def test_bounded_policy_checkpoint_binds_residual_scale(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    config_path = tmp_path/'routing.yaml'
    config = yaml.safe_load(config_path.read_text())
    config.update(forecast_bias_scale=1., policy_residual_scale=.1, epochs=1)
    config_path.write_text(yaml.safe_dump(config))
    result = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'bounded')]))
    assert result['binding']['policy_residual_scale'] == .1
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'bounded/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['validation']['joint_satisfaction_rate'] == result['validation']['joint_satisfaction_rate']


def test_policy_temperature_changes_sampling_not_greedy_order_and_reference_matches():
    router = GRPORouter(4, 2, hidden_dim=8, residual_scale=.1, policy_temperature=.1)
    with torch.no_grad():
        for p in router.policy_net.parameters():
            p.zero_()
        router.reference_net.load_state_dict(router.policy_net.state_dict())
    state, mask, bias = torch.zeros(2, 4), torch.ones(2, 2), torch.tensor([[.2, -.2], [-.2, .2]])
    logits = router(state, mask, logit_bias=bias)
    assert logits.softmax(-1).max(-1).values.min() > .95
    actions = torch.tensor([0, 1])
    old = logits.log_softmax(-1).gather(1, actions[:, None]).flatten().detach()
    loss = router.compute_loss(state, actions, mask, torch.tensor([1., 0.]), torch.zeros(2), old, logit_bias=bias)
    assert float(loss['reference_kl']) == pytest.approx(0., abs=1e-7)


def test_temperature_is_bound_into_frozen_policy(tmp_path, predictor_case):
    from wmsched_llm.multinode.routing import run, build_parser
    common, _ = arguments(tmp_path, predictor_case)
    path = tmp_path/'routing.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg.update(forecast_bias_scale=1., policy_residual_scale=.1, policy_temperature=.1, epochs=1)
    path.write_text(yaml.safe_dump(cfg))
    result = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'temperature')]))
    assert result['binding']['policy_temperature'] == .1
    with pytest.raises(ValueError, match='conflict'):
        run(build_parser().parse_args(common+['--evaluate-only','--checkpoint',str(tmp_path/'temperature/best.pt'),
            '--policy-temperature','1','--out-dir',str(tmp_path/'bad-temperature')]))
