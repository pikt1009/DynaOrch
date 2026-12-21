import pytest
import torch


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize('kind', ['rssm', 'mlp', 'rssm_reset'])
def test_arrival_model_free_rollout_finite_probabilities_and_gradients(kind):
    from wmsched_llm.multinode.load_model import ArrivalModel, arrival_loss
    torch.manual_seed(7)
    model = ArrivalModel(kind=kind, history=3, hidden=8, latent=3)
    history = torch.rand(4, 3, 10)
    history[..., 5:] = .2
    mask = torch.ones(4, 3, dtype=torch.bool)
    result = model(history, mask, steps=3)
    pred = result['predictions']
    assert pred.shape == (4, 3, 10) and torch.isfinite(pred).all()
    assert (pred[..., :5] >= 0).all()
    assert ((pred[..., 1] >= 0) & (pred[..., 1] <= 1)).all()
    assert torch.allclose(pred[..., 5:].sum(-1), torch.ones(4, 3), atol=1e-6)
    targets = torch.rand_like(pred)
    targets[..., 1] = (targets[..., 1] > .5).float()
    targets[..., 5:] = .2
    loss = arrival_loss(result, targets, torch.ones(4, 3, dtype=torch.bool), model.scaling())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_masked_history_and_evaluation_are_deterministic():
    from wmsched_llm.multinode.load_model import ArrivalModel
    model = ArrivalModel(kind='rssm', history=3, hidden=8, latent=3).eval()
    observed = torch.rand(2, 3, 10)
    mask = torch.tensor([[False, False, True], [False, True, True]])
    changed = observed.clone()
    changed[~mask] = 1000.
    torch.manual_seed(1)
    first = model(observed, mask, steps=3)['predictions']
    torch.manual_seed(900)
    second = model(changed, mask, steps=3)['predictions']
    assert torch.equal(first, second)


def test_reset_removes_observed_history_but_mlp_sees_same_window():
    from wmsched_llm.multinode.load_model import ArrivalModel, matched_arrival_width
    x = torch.rand(2, 3, 10)
    y = x.clone()
    y[:, :2] = 2.
    mask = torch.ones(2, 3, dtype=torch.bool)
    reset = ArrivalModel(kind='rssm_reset', history=3, hidden=8, latent=3).eval()
    assert torch.equal(reset(x, mask, steps=2)['predictions'], reset(y, mask, steps=2)['predictions'])
    recurrent = ArrivalModel(kind='rssm', history=3, hidden=8, latent=3)
    width = matched_arrival_width(history=3, hidden=8, latent=3)
    mlp = ArrivalModel(kind='mlp', history=3, hidden=8, latent=3, mlp_width=width)
    n1, n2 = [sum(p.numel() for p in m.parameters()) for m in (recurrent, mlp)]
    assert abs(n1-n2)/n1 < .05
    mlp.eval()
    assert not torch.equal(mlp(x, mask, steps=2)['predictions'], mlp(y, mask, steps=2)['predictions'])


def test_missing_future_targets_are_excluded_from_loss():
    from wmsched_llm.multinode.load_model import ArrivalModel, arrival_loss
    model = ArrivalModel(kind='mlp', history=2)
    output = model(torch.rand(2, 2, 10), torch.ones(2, 2, dtype=torch.bool), steps=2)
    target = output['predictions'].detach().clone()
    valid = torch.tensor([[True, False], [False, False]])
    first = arrival_loss(output, target, valid, model.scaling())
    target[~valid] = 9999.
    assert torch.equal(first, arrival_loss(output, target, valid, model.scaling()))
