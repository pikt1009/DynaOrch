import copy

import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_residual import prepared


def test_all_candidate_labels_are_deduplicated_and_train_only():
    from wmsched_llm.multinode.quality import pack_requests, split_requests
    data = prepared()
    first = pack_requests(data)
    assert first['targets'].shape == (3, 2)
    assert len(first['keys']) == 3
    changed = copy.deepcopy(data)
    changed['episodes']['train'].append(copy.deepcopy(changed['episodes']['train'][0]))
    changed['episodes']['validation'][0]['quality'].zero_()
    second = pack_requests(changed)
    assert first['keys'] == second['keys']
    assert torch.equal(first['features'], second['features'])
    assert torch.equal(first['targets'], second['targets'])
    fit, monitor = split_requests(first['keys'], 2026, .25)
    assert not set(fit.tolist()) & set(monitor.tolist())
    assert len(fit)+len(monitor) == 3
    changed['episodes']['train'][-1]['quality'][0, 0] = 1-changed['episodes']['train'][-1]['quality'][0, 0]
    with pytest.raises(ValueError, match='conflict|inconsistent'):
        pack_requests(changed)


def test_pairwise_loss_ignores_ties_and_trains_discordant_order():
    from wmsched_llm.multinode.quality import pairwise_quality_loss
    logits = torch.zeros(2, 3, requires_grad=True)
    truth = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
    references = torch.tensor([0, 0])
    loss = pairwise_quality_loss(logits, truth, references)
    assert loss.tolist() == pytest.approx([torch.log(torch.tensor(2.)).item()]*2)
    loss.sum().backward()
    assert logits.grad[0].tolist() == pytest.approx([-.5, .5, 0.])
    assert logits.grad[1].tolist() == pytest.approx([.5, -.5, 0.])


def test_quality_branch_ignores_resources_and_preserves_latency(predictor_case):
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    data, base, normalization, _ = predictor_case
    cfg = dict(feature_dim=base.head[0].in_features-base.hidden_dim-base.latent_dim,
               feedback_dim=base.posterior.in_features-base.hidden_dim,
               hidden_dim=base.hidden_dim, latent_dim=base.latent_dim,
               quality_action_dim=len(data['actions']))
    model = ResidualForecaster(**cfg)
    model.load_state_dict(base.state_dict(), strict=False)
    batch = pack_batch(data, 'train')
    model.eval()
    with torch.no_grad():
        old = base(batch, normalization)
        before = model(batch, normalization)
        assert torch.equal(before['latency_s'], old['latency_s'])
        altered = {k: v.clone() for k, v in batch.items()}
        for node in range(len(data['nodes'])):
            altered['features'][..., node*17:node*17+6] += 100.
            altered['features'][..., node*17+10:node*17+12] += 100.
        altered['feedback'] += 10.
        after = model(altered, normalization)
        assert torch.equal(before['quality_prob'], after['quality_prob'])


def test_quality_training_preserves_base_weights_and_frozen_predictions(tmp_path, predictor_case):
    from wmsched_llm.multinode.quality import build_parser, run
    from wmsched_llm.world_model.replay import sha256
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.session import MultiNodeSession
    data, _, _, base_path = predictor_case
    data_path = tmp_path/'replay.pt'
    torch.save(data, data_path)
    base = torch.load(base_path, weights_only=True)
    base['binding']['dataset_sha256'] = sha256(data_path)
    torch.save(base, base_path)
    config = tmp_path/'quality.yaml'
    config.write_text(yaml.safe_dump(dict(seed=2026, cpu_threads=1, epochs=4, patience=3,
        batch_size=8, learning_rate=.01, weight_decay=.01, hidden_dim=8, monitor_fraction=.25)))
    common = ['--config', str(config), '--dataset', str(data_path), '--device', 'cpu']
    report = run(build_parser().parse_args(common+['--base-checkpoint', str(base_path),
        '--out-dir', str(tmp_path/'trained')]))
    assert report['base_weights_unchanged']
    saved = torch.load(tmp_path/'trained/best.pt', weights_only=True)
    assert all(torch.equal(value, saved['model'][key]) for key, value in base['model'].items())
    assert saved['binding'] == base['binding']
    assert report['fit_requests']+report['monitor_requests'] == 3
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/selection.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['monitor'] == report['monitor']
    assert frozen['weights_updated'] is False
    selection = torch.load(tmp_path/'trained/selection.pt', weights_only=True)
    changed = copy.deepcopy(selection)
    key = next(key for key in base['model'] if changed['model'][key].is_floating_point())
    changed['model'][key].add_(1.)
    torch.save(changed, tmp_path/'modified-base.pt')
    with pytest.raises(ValueError, match='base|integrity|quality|Quality'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'modified-base.pt'), '--out-dir', str(tmp_path/'bad-base')]))
    wrong = copy.deepcopy(selection)
    wrong['binding']['contract_hash'] = 'wrong'
    torch.save(wrong, tmp_path/'wrong-contract.pt')
    with pytest.raises(ValueError, match='binding|contract|hash|topology'):
        run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
            str(tmp_path/'wrong-contract.pt'), '--out-dir', str(tmp_path/'bad-contract')]))
    for field in ('normalization', 'model_config'):
        altered = copy.deepcopy(selection)
        if field == 'normalization':
            altered[field]['features_mean'].add_(1.)
        else:
            altered[field]['residual_scale_s'] *= 2.
        torch.save(altered, tmp_path/(field+'.pt'))
        with pytest.raises(ValueError, match='integrity|base'):
            FrozenNodePredictor(data, sha256(data_path), tmp_path/(field+'.pt'))
    old = FrozenNodePredictor(data, sha256(data_path), base_path)
    new = FrozenNodePredictor(data, sha256(data_path), tmp_path/'trained/best.pt')
    session = MultiNodeSession(data['episodes']['validation'][0], data['catalog'], data['nodes'], data['config'])
    assert torch.equal(old.predict(session)['latency_s'], new.predict(session)['latency_s'])
    assert (tmp_path/'trained/manifest.json').is_file()


def test_pairwise_training_uses_train_reference_and_preserves_default_control(tmp_path, predictor_case):
    from wmsched_llm.multinode.quality import build_parser, pack_requests, pairwise_reference_actions, run
    from wmsched_llm.world_model.replay import sha256
    data, _, _, base_path = predictor_case
    packed = pack_requests(data)
    assert pairwise_reference_actions(packed, data).tolist() == [0, 0, 0]
    data_path = tmp_path/'replay.pt'
    torch.save(data, data_path)
    base = torch.load(base_path, weights_only=True)
    base['binding']['dataset_sha256'] = sha256(data_path)
    torch.save(base, base_path)
    config_path = tmp_path/'quality.yaml'
    config = dict(seed=2026, cpu_threads=1, epochs=2, patience=2, batch_size=8,
                  learning_rate=.01, weight_decay=.01, hidden_dim=8, monitor_fraction=.25)
    common = ['--config', str(config_path), '--dataset', str(data_path), '--device', 'cpu',
              '--base-checkpoint', str(base_path)]
    config_path.write_text(yaml.safe_dump(config))
    run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'marginal')]))
    config['pairwise_loss_weight'] = 1.
    config_path.write_text(yaml.safe_dump(config))
    report = run(build_parser().parse_args(common+['--out-dir', str(tmp_path/'pairwise')]))
    import pandas as pd
    marginal_loss = pd.read_csv(tmp_path/'marginal/training_history.csv')['loss'][1]
    paired_loss = pd.read_csv(tmp_path/'pairwise/training_history.csv')['loss'][1]
    assert paired_loss > marginal_loss
    paired = torch.load(tmp_path/'pairwise/selection.pt', weights_only=True)
    assert report['pairwise_loss_weight'] == 1.
    assert paired['request_quality_training']['pairwise_loss_weight'] == 1.
    assert all(torch.equal(value, paired['model'][name]) for name, value in base['model'].items())
    history = pd.read_csv(tmp_path/'pairwise/training_history.csv')
    selected = history.loc[history['epoch'] == report['best_epoch']].iloc[0]
    assert report['monitor']['balanced_pairwise_loss'] == pytest.approx(selected['balanced_pairwise_loss'])
    assert report['monitor']['selection_score'] == pytest.approx(selected['selection_score'])
    assert report['monitor']['selection_score'] == pytest.approx(
        report['monitor']['balanced_brier']+report['monitor']['balanced_pairwise_loss'])
    assert paired['request_quality_training']['monitor'] == report['monitor']
    config_path.write_text(yaml.safe_dump({key: value for key, value in config.items()
                                            if key != 'pairwise_loss_weight'}))
    frozen = run(build_parser().parse_args(['--config', str(config_path), '--dataset', str(data_path),
        '--device', 'cpu', '--evaluate-only', '--checkpoint', str(tmp_path/'pairwise/selection.pt'),
        '--out-dir', str(tmp_path/'frozen-pairwise')]))
    assert frozen['monitor'] == report['monitor']
    assert frozen['pairwise_loss_weight'] == 1.


def test_missing_actual_candidate_scores_are_not_converted_to_failures():
    from wmsched_llm.multinode.quality import pack_requests
    data = prepared()
    data['episodes']['train'][0]['quality'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite|score'):
        pack_requests(data)


def test_quality_prior_is_task_specific_not_an_easy_pooled_baseline():
    from wmsched_llm.multinode.quality import pack_requests, _initialize_head
    from wmsched_llm.multinode.residual import RequestQualityHead
    data = prepared()
    mbpp = copy.deepcopy(data['episodes']['train'][0])
    mbpp['datasets'] = ['mbpp']*3
    mbpp['request_ids'] = ['mb_'+key for key in mbpp['request_ids']]
    mbpp['context'][:, 6] = 1.
    mbpp['quality'].zero_()
    data['episodes']['train'].append(mbpp)
    packed = pack_requests(data)
    head = RequestQualityHead(3, 8)
    _initialize_head(head, packed, torch.arange(6))
    with torch.no_grad():
        probabilities = head.logits(packed['features']).sigmoid()
    for i, key in enumerate(packed['keys']):
        assert float(probabilities[i, 0]) == pytest.approx(2/3 if key[0]=='gsm8k' else 1e-4)
