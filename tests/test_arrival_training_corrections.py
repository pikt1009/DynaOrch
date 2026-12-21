import pytest
import torch


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def test_v3_has_observation_reconstruction_without_future_input():
    from wmsched_llm.multinode.load_model import ArrivalModel
    model = ArrivalModel(history=3, hidden=8, latent=3, training_protocol='physical_reconstruction_v1').eval()
    x = torch.rand(2, 3, 10)
    mask = torch.tensor([[False, True, True], [True, True, True]])
    first = model(x, mask, steps=2)
    assert first['reconstruction'].shape == x.shape
    changed = x.clone()
    changed[~mask] = 999.
    second = model(changed, mask, steps=2)
    assert torch.equal(first['predictions'], second['predictions'])
    assert torch.equal(first['reconstruction'][mask], second['reconstruction'][mask])


def test_physical_interval_loss_is_minimized_by_arithmetic_mean_not_log_mean():
    from wmsched_llm.multinode.load_model import physical_descriptor_loss
    y = torch.zeros(2, 10)
    y[:, 0] = torch.log1p(torch.tensor([0., 18.]))
    y[:, 1] = .5
    y[:, 4] = 1.
    y[:, 5:] = .2
    scale = dict(std=torch.ones(10), interval_std_s=torch.tensor(9.))
    arithmetic = y.clone()
    arithmetic[:, 0] = torch.log1p(torch.tensor(9.))
    geometric = arithmetic.clone()
    geometric[:, 0] = y[:, 0].mean()
    assert physical_descriptor_loss(arithmetic, y, scale) < physical_descriptor_loss(geometric, y, scale)


@pytest.mark.parametrize('kind', ['rssm', 'mlp', 'rssm_reset'])
def test_reconstruction_loss_masks_padding_and_has_finite_gradients(kind):
    from wmsched_llm.multinode.load_model import ArrivalModel, arrival_loss
    model = ArrivalModel(kind=kind, history=3, hidden=8, latent=3, training_protocol='physical_reconstruction_v1')
    x = torch.rand(2, 3, 10)
    x[..., 5:] = .2
    mask = torch.tensor([[False, False, True], [False, True, True]])
    out = model(x, mask, steps=2)
    target = out['predictions'].detach().clone()
    valid = torch.ones(2, 2, dtype=torch.bool)
    kwargs = dict(observed=x, observed_mask=mask, reconstruction_weight=1.)
    first = arrival_loss(out, target, valid, model.scaling(), **kwargs)
    changed = x.clone()
    changed[~mask] = float('nan')
    kwargs['observed'] = changed
    second = arrival_loss(out, target, valid, model.scaling(), **kwargs)
    assert torch.equal(first, second)
    first.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_corrected_mlp_budget_matches_corrected_rssm():
    from wmsched_llm.multinode.load_model import ArrivalModel
    models = [ArrivalModel(kind=k, training_protocol='physical_reconstruction_v1') for k in ('rssm', 'mlp')]
    counts = [sum(p.numel() for p in m.parameters()) for m in models]
    assert abs(counts[0]-counts[1])/counts[0] < .05


def test_training_protocol_rejects_unknown_value():
    from wmsched_llm.multinode.multistep import validate_config
    cfg = dict(seed=1, cpu_threads=1, history=3, horizon=4, hidden=8, latent=3,
        beam_width=2, epochs=2, batch_size=4, learning_rate=.001, patience=2, beta=.001,
        enable_probe=False, training_protocol='typo')
    with pytest.raises(ValueError, match='training_protocol'):
        validate_config(cfg)


def test_checkpoint_selection_uses_future_loss_not_observation_reconstruction():
    from wmsched_llm.multinode.load_model import ArrivalModel, physical_descriptor_loss
    from wmsched_llm.multinode.multistep import evaluate_arrivals
    torch.manual_seed(2)
    model = ArrivalModel(history=3, hidden=8, latent=3, training_protocol='physical_reconstruction_v1').eval()
    x = torch.rand(2, 3, 10)
    x[..., 5:] = .2
    mask = torch.ones(2, 3, dtype=torch.bool)
    pred = model(x, mask, steps=1)['predictions'].detach()
    batch = dict(history=x, history_mask=mask, targets=pred.clone(), target_mask=torch.ones(2, 1, dtype=torch.bool))
    cfg = dict(batch_size=2, horizon=2, beta=.001, reconstruction_weight=100.)
    result = evaluate_arrivals(model, batch, cfg, 'cpu')
    expected = float(physical_descriptor_loss(pred[:, 0], pred[:, 0], model.scaling()))
    assert result['selection_loss'] == pytest.approx(expected)


def test_terminal_observation_still_trains_reconstruction_without_future_labels():
    from wmsched_llm.multinode.load_model import ArrivalModel, arrival_loss
    model = ArrivalModel(history=3, hidden=8, latent=3, training_protocol='physical_reconstruction_v1')
    x = torch.rand(1, 3, 10)
    x[..., 5:] = .2
    mask = torch.ones(1, 3, dtype=torch.bool)
    output = model(x, mask, steps=2)
    target = torch.full_like(output['predictions'], float('nan'))
    loss = arrival_loss(output, target, torch.zeros(1, 2, dtype=torch.bool), model.scaling(),
                        beta=0., observed=x, observed_mask=mask)
    assert loss > 0
    loss.backward()
    assert model.posterior[-1].weight.grad.abs().sum() > 0
