import copy

import pytest
import torch

from tests.test_multinode_stage1 import config
from tests.test_service_trajectory import case


def prepared():
    from wmsched_llm.multinode.prepare import build_dataset
    return build_dataset(case(), config())[0]


@pytest.mark.parametrize('kind', ['rssm', 'mlp'])
def test_zero_residual_preserves_causal_baseline_and_quality_prior(kind):
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    data = prepared()
    batch = pack_batch(data, 'validation')
    model = ResidualForecaster(batch['features'].shape[-1], batch['feedback'].shape[-1],
                               kind=kind, hidden_dim=8, latent_dim=3)
    output = model(batch)
    assert torch.equal(output['latency_s'], batch['baseline_s'])
    assert torch.allclose(output['quality_prob'], batch['quality_prior'], atol=1e-6)


def test_prediction_features_never_read_quality_latency_or_future_feedback():
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    data = prepared()
    first = pack_batch(data, 'validation')
    changed = copy.deepcopy(data)
    changed['batches']['validation']['quality'].zero_()
    changed['batches']['validation']['latency'].fill_(10.)
    second = pack_batch(changed, 'validation')
    assert torch.equal(first['features'], second['features'])
    model = ResidualForecaster(first['features'].shape[-1], first['feedback'].shape[-1],
                               kind='rssm', hidden_dim=8, latent_dim=3)
    torch.nn.init.normal_(model.head[-1].weight, std=.1)
    normal = model(first)['latency_s']
    second = {k: v.clone() for k, v in first.items()}
    second['feedback'][:, 1:] += 20.
    altered = model(second)['latency_s']
    assert torch.equal(normal[:, :2], altered[:, :2])
    assert not torch.equal(normal[:, 2:], altered[:, 2:])


def test_mlp_has_no_feedback_dependency_and_signed_residual_can_reduce_latency():
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    batch = pack_batch(prepared(), 'validation')
    model = ResidualForecaster(batch['features'].shape[-1], batch['feedback'].shape[-1],
                               kind='mlp', hidden_dim=8, latent_dim=3)
    with torch.no_grad():
        model.head[-1].bias[0] = -.1
    first = model(batch)['latency_s']
    assert (first <= batch['baseline_s']).all()
    assert (first < batch['baseline_s']).any()
    batch['feedback'] += 99.
    assert torch.equal(first, model(batch)['latency_s'])


def test_normalization_is_train_only_and_frozen_prediction_is_rng_independent():
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch, fit_normalization
    data = prepared()
    train = pack_batch(data, 'train')
    norm = fit_normalization(train)
    data['batches']['validation']['state'][..., :3] += 200.
    assert all(torch.equal(norm[k], fit_normalization(pack_batch(data, 'train'))[k]) for k in norm)
    model = ResidualForecaster(train['features'].shape[-1], train['feedback'].shape[-1],
                               kind='rssm', hidden_dim=8, latent_dim=3)
    torch.nn.init.normal_(model.head[-1].weight, std=.1)
    torch.manual_seed(1)
    first = model(train, norm)['latency_s']
    torch.manual_seed(999)
    assert torch.equal(first, model(train, norm)['latency_s'])


def test_residual_cpu_training_frozen_roundtrip_and_hash_rejection(tmp_path):
    import yaml
    from wmsched_llm.multinode.residual import build_parser, run
    data = prepared()
    path = tmp_path/'replay.pt'
    torch.save(data, path)
    cfg = config()
    cfg.update(forecast_kind='rssm', residual_scale_s=5., auxiliary_weight=.05)
    conf = tmp_path/'config.yaml'
    conf.write_text(yaml.safe_dump(cfg))
    common = ['--config', str(conf), '--dataset', str(path), '--device', 'cpu']
    report = run(build_parser().parse_args(common + ['--training-seed', '2027', '--out-dir', str(tmp_path/'train')]))
    frozen = run(build_parser().parse_args(common + ['--evaluate-only', '--checkpoint',
        str(tmp_path/'train/best.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['metrics'] == report['metrics']
    assert frozen['weights_updated'] is False
    assert report['best_epoch'] >= 0
    assert report['training_seed'] == 2027
    assert report['metrics']['selection_score'] <= report['initial_metrics']['selection_score']
    data['batches']['validation']['latency'] += .01
    torch.save(data, path)
    with pytest.raises(ValueError, match='contract|hash'):
        run(build_parser().parse_args(common + ['--evaluate-only', '--checkpoint',
            str(tmp_path/'train/best.pt'), '--out-dir', str(tmp_path/'wrong')]))


def test_nonfinite_feedback_and_invalid_quality_anchor_are_rejected():
    from wmsched_llm.multinode.residual import pack_batch
    data = prepared()
    data['batches']['train']['observation'][0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        pack_batch(data, 'train')
    data = prepared()
    data['quality_baseline']['gsm8k'][0] = 1.1
    with pytest.raises(ValueError, match='prior|quality'):
        pack_batch(data, 'train')


def test_explicit_refusal_remains_exact_even_after_learning():
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    batch = pack_batch(prepared(), 'validation')
    batch['reject'][:] = True
    model = ResidualForecaster(batch['features'].shape[-1], batch['feedback'].shape[-1],
                               hidden_dim=8, latent_dim=3)
    torch.nn.init.normal_(model.head[-1].weight)
    pred = model(batch)
    assert torch.equal(pred['latency_s'], batch['baseline_s'])
    assert pred['quality_prob'].eq(0).all()
    assert pred['constraint_prob'].eq(1).all()


@pytest.mark.parametrize('key,value', [('quality', 2.), ('constraint_violation', 2.), ('latency', 99.)])
def test_invalid_supervision_is_rejected_before_optimization(key, value):
    from wmsched_llm.multinode.residual import pack_batch
    data = prepared()
    data['batches']['train'][key][0, 0, 0] = value
    with pytest.raises(ValueError, match='target|finite|binary'):
        pack_batch(data, 'train')


def test_task_prior_coverage_is_mandatory():
    from wmsched_llm.multinode.residual import pack_batch
    data = prepared()
    data['quality_baseline'].clear()
    with pytest.raises(ValueError, match='prior'):
        pack_batch(data, 'train')


@pytest.mark.parametrize('kind', ['rssm', 'mlp'])
def test_endpoint_quality_anchors_are_preserved_exactly(kind):
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    batch = pack_batch(prepared(), 'train')
    batch['quality_prior'][0, :, 0] = torch.tensor([0., 1., .5])
    model = ResidualForecaster(batch['features'].shape[-1], batch['feedback'].shape[-1],
                               kind=kind, hidden_dim=8, latent_dim=3)
    assert torch.equal(model(batch)['quality_prob'], batch['quality_prior'])


def test_reset_history_ablation_keeps_capacity_but_removes_past_feedback():
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    batch = pack_batch(prepared(), 'train')
    model = ResidualForecaster(batch['features'].shape[-1], batch['feedback'].shape[-1],
                               hidden_dim=8, latent_dim=3, history_mode='reset')
    torch.nn.init.normal_(model.head[-1].weight, std=.1)
    first = model(batch)['latency_s']
    batch['feedback'] += 100.
    assert torch.equal(first, model(batch)['latency_s'])


def test_capacity_matched_mlp_has_same_inputs_and_near_equal_parameters():
    from wmsched_llm.multinode.residual import ResidualForecaster, matched_mlp_width, pack_batch
    batch = pack_batch(prepared(), 'train')
    dims = dict(feature_dim=batch['features'].shape[-1], feedback_dim=batch['feedback'].shape[-1],
                hidden_dim=32, latent_dim=8)
    rssm = ResidualForecaster(**dims)
    width = matched_mlp_width(**dims)
    mlp = ResidualForecaster(**dict(dims, hidden_dim=width), kind='mlp')
    n, m = (sum(p.numel() for p in model.parameters()) for model in (rssm, mlp))
    assert abs(n-m)/n < .01
    assert mlp(batch)['latency_s'].shape == batch['baseline_s'].shape


@pytest.mark.parametrize('request_source', ['cli', 'yaml'])
def test_frozen_small_mlp_cannot_be_mislabeled_as_capacity_matched(tmp_path, request_source):
    import yaml
    from wmsched_llm.multinode.residual import build_parser, run
    path, conf = tmp_path/'replay.pt', tmp_path/'config.yaml'
    torch.save(prepared(), path)
    conf.write_text(yaml.safe_dump(config()))
    common = ['--config', str(conf), '--dataset', str(path), '--device', 'cpu', '--forecast-kind', 'mlp']
    run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'small')]))
    options = ['--capacity-match-mlp'] if request_source == 'cli' else []
    if request_source == 'yaml':
        conf.write_text(yaml.safe_dump(dict(config(), capacity_match_mlp=True)))
    with pytest.raises(ValueError, match='capacity'):
        run(build_parser().parse_args(common+options+['--evaluate-only',
            '--checkpoint', str(tmp_path/'small/best.pt'), '--out-dir', str(tmp_path/'wrong_control')]))
