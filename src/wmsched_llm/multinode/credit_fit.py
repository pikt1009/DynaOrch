"""Refit locked inner TRAIN heads to obtain label-excluded credit support data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import torch

from .alignment import PINS, file_hash, restore_inputs, training_view
from .credit_reliability import CreditReliability, PROTOCOL
from .quality import _fit, pack_requests
from .residual import RequestQualityHead
from .semantic import semantic_rows
from .session import MultiNodeSession, digest


def inner_oof_predictions(packed, plan, epochs, config):
    count = len(packed['keys'])
    universe, predicted = set(range(count)), set()
    if len(plan) != 3 or len(epochs) != len(plan):
        raise ValueError('Three locked inner folds required')
    for inner, budget in zip(plan, epochs):
        fit, holdout = set(inner['refit']), set(inner['holdout'])
        if (not fit or not holdout or fit & holdout or fit | holdout != universe
                or predicted & holdout or len(fit) != len(inner['refit'])
                or len(holdout) != len(inner['holdout']) or type(budget) is not int or budget < 0):
            raise ValueError('Inner TRAIN/holdout overlap or partition mismatch')
        predicted.update(holdout)
    if predicted != universe:
        raise ValueError('Incomplete inner-OOF partition')
    values = torch.full((count, 2, 4), float('nan'))
    audit = []
    for inner, budget in zip(plan, epochs):
        fit, holdout = torch.tensor(inner['refit']), torch.tensor(inner['holdout'])
        torch.manual_seed(config['seed'])
        head = RequestQualityHead(5, 32, packed['features'].shape[-1]-8)
        references = {}
        for task in {packed['keys'][i][0] for i in fit.tolist()}:
            ids = [i for i in fit.tolist() if packed['keys'][i][0] == task]
            references[task] = int(packed['targets'][ids].mean(0).argmax())
        view = dict(packed, reference_actions=torch.tensor([references.get(key[0], 0) for key in packed['keys']]))
        # Fixed budgets were selected on the same inner fit/monitor partitions
        # in the pinned prior run. No heldout metrics can select this refit.
        _fit(head, view, fit, fit, config, epochs=budget)
        head.eval().requires_grad_(False)
        with torch.no_grad():
            for index, name in enumerate(('features', 'probe_features')):
                values[holdout, index] = head.logits(packed[name][holdout])[:, :4].sigmoid()
        audit.append(dict(refit_keys_sha256=digest([packed['keys'][i] for i in fit.tolist()]),
            holdout_keys_sha256=digest([packed['keys'][i] for i in holdout.tolist()]),
            fit_requests=len(fit), oof_requests=len(holdout), epochs=budget))
    if not torch.isfinite(values).all():
        raise RuntimeError('Missing inner-OOF predictions')
    return values, audit


def fit_all(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(4)
    data, restored, bundle = restore_inputs(root, 'cpu')
    plan_path = root/'analysis/relative_quality_calibration_20261026_v1/development_run_03/locked_plan.json'
    if file_hash(plan_path) != bundle['locked_plan_sha256']:
        raise ValueError('Original inner split / epoch protocol changed')
    locked = json.loads(plan_path.read_text(encoding='utf-8'))
    if list(map(tuple, locked['keys'])) != list(map(tuple, bundle['keys'])):
        raise ValueError('Head bundle / locked key order mismatch')
    all_keys = set(map(tuple, bundle['keys']))
    reserved = set(map(tuple, locked['reserved_keys']))
    if all_keys & reserved or len(reserved) != 280:
        raise ValueError('Reserved split was changed')
    protocol = dict(protocol=PROTOCOL, source_heads_sha256=PINS['heads'][1],
        locked_plan_sha256=file_hash(plan_path), code_sha256=file_hash(__file__),
        interpretation='TRAIN-OOF aggregate heuristic, not a true-quality guarantee',
        outer_reserved_scored=False, original_validation_or_test_used=False)
    (output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    results, files = [], []
    for fold in locked['folds']:
        began = time.perf_counter()
        number = fold['number']
        training = {tuple(bundle['keys'][i]) for i in fold['training']}
        excluded = all_keys-training | reserved
        view = training_view(data, training, excluded)
        packed = pack_requests(view)
        vectors = semantic_rows(restored['predictor'].semantic_bank, packed['keys'], 'train')
        for name in ('features', 'probe_features'):
            packed[name] = torch.cat((packed[name], vectors), -1)
        lookup = {key: i for i, key in enumerate(packed['keys'])}
        inner_plan = [dict(refit=[lookup[tuple(bundle['keys'][i])] for i in inner['refit']],
            holdout=[lookup[tuple(bundle['keys'][i])] for i in inner['holdout']]) for inner in fold['inner']]
        epochs = [item['selected_epoch'] for item in bundle['folds'][number]['inner_selections']]
        print(f'credit fit fold={number} TRAIN={len(training)}; inner budgets={epochs}', flush=True)
        predictions, audit = inner_oof_predictions(packed, inner_plan, epochs, locked['training_config'])
        masks = {key: set() for key in packed['keys']}
        for episode in view['episodes']['train']:
            session = MultiNodeSession(episode, data['catalog'], data['nodes'], data['config'])
            for cursor, key in enumerate(zip(episode['datasets'], episode['request_ids'])):
                session.env.cursor = cursor
                masks[key].add(tuple(session.mask().tolist()))
        rows = []
        for index, key in enumerate(packed['keys']):
            for flags in sorted(masks[key]):
                allowed = torch.tensor(flags)
                reference = int(torch.tensor(data['quality_baseline'][key[0]]).masked_fill(~allowed, -torch.inf).argmax())
                if reference == 4:
                    continue
                for candidate in range(4):
                    if not flags[candidate] or candidate == reference:
                        continue
                    for probe_view in (0, 1):
                        if probe_view and not packed['probe_available'][index]:
                            continue
                        rows.append(dict(task=key[0], request=key[1], view=probe_view,
                            candidate=candidate, reference=reference,
                            predicted_delta=float(predictions[index, probe_view, candidate].double()
                                -predictions[index, probe_view, reference].double()),
                            actual_delta=float(packed['targets'][index, candidate]-packed['targets'][index, reference])))
        frame = pd.DataFrame(rows)
        rule = CreditReliability.fit(frame, training)
        folder = output/f'fold_{number}'
        folder.mkdir()
        frame.to_parquet(folder/'train_oof_pairs.parquet', index=False)
        artifact = dict(protocol=PROTOCOL, fold=number, source_heads_sha256=PINS['heads'][1],
            rule=rule.state(), inner_audit=audit, training_keys_sha256=digest(sorted(training)),
            weights_updated='temporary inner quality heads only; original models untouched',
            elapsed_s=time.perf_counter()-began)
        target = folder/'rule.json'
        target.write_text(json.dumps(artifact, indent=2), encoding='utf-8')
        files.append(dict(path=target.relative_to(output).as_posix(), sha256=file_hash(target)))
        result = dict(fold=number, train_requests=len(training), oof_pairs=len(frame),
            positive_cells=rule.positive_cells, total_cells=len(rule.state()['cells']), elapsed_s=artifact['elapsed_s'])
        results.append(result)
        print(json.dumps(result), flush=True)
    summary = dict(protocol=PROTOCOL, folds=results, elapsed_s=time.perf_counter()-started,
        files=files, original_models_updated=False, reserved_scored=False)
    (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def load_rule(directory, fold, training_keys):
    directory = Path(directory)
    manifest = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    relative = f'fold_{fold}/rule.json'
    matches = [row for row in manifest['files'] if row['path'] == relative]
    path = directory/relative
    if len(matches) != 1 or matches[0]['sha256'] != file_hash(path):
        raise ValueError('Credit rule file binding mismatch')
    artifact = json.loads(path.read_text(encoding='utf-8'))
    expected = digest(sorted(training_keys))
    if (artifact['protocol'] != PROTOCOL or artifact['fold'] != fold
            or artifact['source_heads_sha256'] != PINS['heads'][1]
            or artifact['training_keys_sha256'] != expected or artifact['rule']['training_keys_sha256'] != expected):
        raise ValueError('Credit rule TRAIN/head/fold binding mismatch')
    return CreditReliability.from_state(artifact['rule'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    fit_all(args.root, args.out_dir)
