import copy
import json

import pandas as pd
import pytest
import torch
import yaml

from tests.test_multinode_predictor import predictor_case
from tests.test_multinode_residual import prepared


def semantic_case(data):
    from wmsched_llm.difficulty.probe_model import FEATURE_SCHEMA
    from wmsched_llm.multinode.semantic import PROTOCOL
    data['provenance']['stage1_sha256'] = 'a'*64
    keys = sorted({(task, phase, request) for phase, episodes in data['episodes'].items()
                   for ep in episodes for task, request in zip(ep['datasets'], ep['request_ids'])})
    vectors = torch.nn.functional.normalize(torch.arange(1, len(keys)*3+1).reshape(-1, 3).float(), dim=-1)
    signature = dict(schema='probe_features_v1', feature_schema=list(FEATURE_SCHEMA),
                     inputs=['b'*64, 'c'*64, 'a'*64])
    return dict(protocol=PROTOCOL, keys=keys, embeddings=vectors, stage1_sha256='a'*64,
                cache_signatures={phase: copy.deepcopy(signature) for phase in ('train', 'validation')})


def test_semantics_reject_missing_cross_split_and_non_prompt_payloads():
    from wmsched_llm.multinode.semantic import validate_semantics, semantic_digest
    data = prepared()
    bank = semantic_case(data)
    validate_semantics(bank, data)
    changed = copy.deepcopy(bank)
    changed['embeddings'][0] = changed['embeddings'][0].flip(0)
    assert semantic_digest(changed) != semantic_digest(bank)
    for kind in ('missing', 'duplicate', 'nan', 'encoder', 'labels', 'split'):
        invalid = copy.deepcopy(bank)
        if kind == 'missing':
            invalid['keys'] = invalid['keys'][:-1]
            invalid['embeddings'] = invalid['embeddings'][:-1]
        elif kind == 'duplicate':
            invalid['keys'][0] = invalid['keys'][1]
        elif kind == 'nan':
            invalid['embeddings'][0, 0] = float('nan')
        elif kind == 'encoder':
            invalid['stage1_sha256'] = 'd'*64
        elif kind == 'labels':
            invalid['targets'] = torch.zeros(len(bank['keys']))
        else:
            task, phase, request = invalid['keys'][0]
            invalid['keys'][0] = (task, 'validation' if phase == 'train' else 'train', request)
        with pytest.raises(ValueError, match='[Ss]emantic'):
            validate_semantics(invalid, data)


def test_cache_export_selects_only_prompt_and_checks_row_binding(tmp_path):
    from wmsched_llm.multinode.semantic import export_semantics, validate_semantics
    from wmsched_llm.world_model.replay import sha256
    data = prepared()
    bank = semantic_case(data)
    root = tmp_path/'processed'
    sources = {}
    for phase in ('train', 'validation'):
        ids = [index for index, key in enumerate(bank['keys']) if key[1] == phase]
        keys = tmp_path/f'{phase}.parquet'
        rows = [bank['keys'][index] for index in ids]
        pd.DataFrame(rows, columns=['dataset', 'split', 'request_id']).to_parquet(keys)
        prompts = []
        for dataset, split, request in rows:
            path = root/dataset/f'{split}.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            prompts.append(path)
            path.write_text(json.dumps(dict(id=request, text=request))+'\n', encoding='utf-8')
        features = torch.cat((bank['embeddings'][ids], torch.full((len(ids), 14), 999.)), -1)
        signature = copy.deepcopy(bank['cache_signatures'][phase])
        signature['inputs'][0] = sha256(keys)
        signature['inputs'].extend(sha256(path) for path in dict.fromkeys(prompts))
        cache = tmp_path/f'{phase}.pt'
        torch.save(dict(signature=signature, values=[features, torch.full((len(ids),), -999)]), cache)
        sources[phase] = (cache, keys)
    exported = export_semantics(data, sources, data_root=root)
    validate_semantics(exported, data)
    assert torch.equal(exported['embeddings'], bank['embeddings'])
    assert 'targets' not in exported
    changed = next(root.rglob('*.jsonl'))
    changed.write_text(changed.read_text(encoding='utf-8')+' ', encoding='utf-8')
    with pytest.raises(ValueError, match='prompt|source|[Ss]emantic'):
        export_semantics(data, sources, data_root=root)
    changed.write_text(changed.read_text(encoding='utf-8').rstrip(' '), encoding='utf-8')
    cache, keys = sources['train']
    frame = pd.read_parquet(keys).iloc[::-1]
    frame.to_parquet(keys)
    with pytest.raises(ValueError, match='cache|signature|[Ss]emantic'):
        export_semantics(data, sources, data_root=root)


def test_latency_risk_fit_matches_latency_head_without_semantic_inputs(predictor_case):
    from types import SimpleNamespace
    from wmsched_llm.multinode.latency_risk import fit_latency_risk
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    data, _, normalization, _ = predictor_case
    batch = pack_batch(data, 'train')
    cfg = dict(feature_dim=batch['features'].shape[-1], feedback_dim=batch['feedback'].shape[-1],
               hidden_dim=8, latent_dim=3, quality_action_dim=len(data['actions']))
    semantic = ResidualForecaster(**cfg, quality_semantic_dim=3).eval()
    plain = ResidualForecaster(**cfg).eval()
    shared = {key: value for key, value in semantic.state_dict().items()
              if key in plain.state_dict() and plain.state_dict()[key].shape == value.shape}
    plain.load_state_dict(shared, strict=False)
    with pytest.raises(ValueError, match='[Ss]emantic'):
        semantic(batch, normalization)
    risk = fit_latency_risk(data, SimpleNamespace(model=semantic, normalization=normalization, device='cpu'))
    reference = fit_latency_risk(data, SimpleNamespace(model=plain, normalization=normalization, device='cpu'))
    assert risk.state() == reference.state()


def test_semantic_head_changes_quality_not_latency_or_authorization(predictor_case):
    from wmsched_llm.multinode.residual import ResidualForecaster, pack_batch
    data, base, normalization, _ = predictor_case
    cfg = dict(feature_dim=base.head[0].in_features-base.hidden_dim-base.latent_dim,
               feedback_dim=base.posterior.in_features-base.hidden_dim,
               hidden_dim=base.hidden_dim, latent_dim=base.latent_dim,
               quality_action_dim=len(data['actions']), quality_semantic_dim=3)
    model = ResidualForecaster(**cfg)
    model.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        model.request_quality.net[0].weight.zero_()
        model.request_quality.net[0].bias.zero_()
        model.request_quality.net[0].weight[0, 8] = 1.
        model.request_quality.net[-1].weight.zero_()
        model.request_quality.net[-1].weight[:, 0] = 1.
    batch = pack_batch(data, 'train')
    with pytest.raises(ValueError, match='[Ss]emantic'):
        model(batch, normalization)
    batch['request_semantics'] = torch.zeros(*batch['features'].shape[:-1], 3)
    before = model(batch, normalization)
    batch['request_semantics'][..., 0] = 1.
    after = model(batch, normalization)
    assert not torch.equal(before['quality_prob'], after['quality_prob'])
    assert torch.equal(before['latency_s'], after['latency_s'])
    assert torch.equal(before['constraint_prob'], after['constraint_prob'])
    assert torch.equal(before['resource_state'], after['resource_state'])


def test_monitor_reports_request_level_relative_losses_and_gains():
    from wmsched_llm.multinode.quality import relative_quality_diagnostics
    from wmsched_llm.multinode.residual import RequestQualityHead
    head = RequestQualityHead(3, 4)
    with torch.no_grad():
        head.prior_logits[0] = torch.tensor([1., -1., 0.])
    packed = dict(keys=[('gsm8k', name) for name in ('one', 'two', 'three')],
                  features=torch.zeros(3, 8), targets=torch.tensor([[1., 0.], [0., 1.], [1., 1.]]))
    report = relative_quality_diagnostics(head, packed, torch.arange(3))
    assert report['gsm8k']['candidate_0_reference_1'] == dict(
        requests=3, allowed=3, losses=1, gains=1, net_correct=0,
        all_losses=1, all_gains=1)
    assert report['gsm8k']['candidate_1_reference_0']['allowed'] == 0


def test_semantic_training_freezing_and_runtime_share_features(tmp_path, predictor_case):
    from wmsched_llm.multinode.quality import build_parser, run, pack_requests
    from wmsched_llm.multinode.semantic import semantic_rows
    from wmsched_llm.multinode.predictor import FrozenNodePredictor
    from wmsched_llm.multinode.session import MultiNodeSession
    from wmsched_llm.world_model.replay import sha256
    data, _, _, base_path = predictor_case
    bank = semantic_case(data)
    dataset = tmp_path/'replay.pt'
    torch.save(data, dataset)
    base = torch.load(base_path, weights_only=True)
    base['binding']['dataset_sha256'] = sha256(dataset)
    torch.save(base, base_path)
    semantic_path = tmp_path/'semantics.pt'
    torch.save(bank, semantic_path)
    config = tmp_path/'quality.yaml'
    config.write_text(yaml.safe_dump(dict(seed=2026, cpu_threads=1, epochs=3, patience=2,
        batch_size=8, learning_rate=.01, weight_decay=.01, hidden_dim=8, monitor_fraction=.25,
        pairwise_loss_weight=1., semantic_features_required=True)))
    common = ['--config', str(config), '--dataset', str(dataset), '--device', 'cpu']
    with pytest.raises(ValueError, match='[Ss]emantic'):
        run(build_parser().parse_args(common+['--base-checkpoint', str(base_path),
            '--out-dir', str(tmp_path/'missing')]))
    report = run(build_parser().parse_args(common+['--base-checkpoint', str(base_path),
        '--semantic-features', str(semantic_path), '--out-dir', str(tmp_path/'trained')]))
    assert report['base_weights_unchanged']
    saved = torch.load(tmp_path/'trained/selection.pt', weights_only=True)
    assert all(torch.equal(value, saved['model'][key]) for key, value in base['model'].items())
    call_config = yaml.safe_load(config.read_text())
    call_config.pop('pairwise_loss_weight')
    call_config.pop('semantic_features_required')
    config.write_text(yaml.safe_dump(call_config))
    frozen = run(build_parser().parse_args(common+['--evaluate-only', '--checkpoint',
        str(tmp_path/'trained/selection.pt'), '--out-dir', str(tmp_path/'frozen')]))
    assert frozen['monitor'] == report['monitor']
    assert frozen['relative_monitor'] == report['relative_monitor']
    assert frozen['semantic_sha256'] == report['semantic_sha256']
    assert frozen['semantic_dim'] == 3
    bundle = FrozenNodePredictor(data, sha256(dataset), tmp_path/'trained/best.pt')
    old = FrozenNodePredictor(data, sha256(dataset), base_path)
    ep = data['episodes']['train'][0]
    session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
    prediction = bundle.predict(session)
    assert torch.equal(prediction['latency_s'], old.predict(session)['latency_s'])
    packed = pack_requests(data)
    key = (ep['datasets'][0], ep['request_ids'][0])
    index = packed['keys'].index(key)
    features = torch.cat((packed['features'][index:index+1], semantic_rows(bank, [key], 'train')), -1)
    expected = bundle.model.request_quality.logits(features).sigmoid()[0].detach()
    expected[-1] = 0.
    assert torch.allclose(prediction['quality_prob'], expected)
    assert torch.equal(bundle.fork().predict(session)['quality_prob'], prediction['quality_prob'])
    scenarios = bundle.scenarios(session, packed['features'][index:index+1, 3:8])
    assert torch.allclose(scenarios['quality_prob'][0], prediction['quality_prob'])
    altered = copy.deepcopy(ep)
    altered['quality'] = 1-altered['quality']
    alternate = MultiNodeSession(altered, data['catalog'], data['nodes'], data['config'])
    assert torch.equal(bundle.predict(alternate)['quality_prob'], prediction['quality_prob'])
    saved['request_quality_semantics']['embeddings'][0] = saved['request_quality_semantics']['embeddings'][0].flip(0)
    torch.save(saved, tmp_path/'tampered.pt')
    with pytest.raises(ValueError, match='[Ss]emantic'):
        FrozenNodePredictor(data, sha256(dataset), tmp_path/'tampered.pt')
