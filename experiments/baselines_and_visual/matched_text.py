import math
import json
from pathlib import Path
import sys

import pandas as pd
import torch

from wmsched_llm.baselines.irt_router import IRTRouter
from wmsched_llm.baselines.mixllm import MixLLMRouter
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.session import MultiNodeSession


def run_replay(data, choose):
    rows = []
    for episode, ep in enumerate(data['episodes']['train']):
        session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
        while not session.env.done:
            t = session.env.cursor
            session.begin_decision(enable_probe=False)
            candidates = [i for i, allowed in enumerate(session.mask()) if allowed]
            if session.actions[candidates[0]]['kind'] == 'reject':
                action = candidates[0]
            else:
                key = (ep['datasets'][t], ep['request_ids'][t])
                action = choose(session, candidates, key)
            rows.append(dict(session.step(action), episode=episode))
        session.env.drain()
    return pd.DataFrame(rows)


def target(session, action):
    placement = session.actions[action]
    return placement['node_index'], placement['registry_index']


def least_loaded(session, actions, key):
    estimates = session.env.estimates()
    return min(actions, key=lambda a: (float(session.env.node_state(target(session, a)[0])[0]),
                                       estimates[target(session, a)], a))


def analytic(session, actions, key):
    estimates = session.env.estimates()
    return min(actions, key=lambda a: (estimates[target(session, a)], a))


def choose_model(route, prompts):
    def choose(session, actions, key):
        names = {a: session.actions[a]['instance_key'] for a in actions}
        selected = route(prompts[key], list(dict.fromkeys(names.values())))
        return analytic(session, [a for a in actions if names[a] == selected], key)
    return choose


def gather(data):
    rows = {}
    for ep in data['episodes']['train']:
        for t, key in enumerate(zip(ep['datasets'], ep['request_ids'])):
            scores = ep['quality'][t].ge(1 - 1e-9)
            if key in rows and not torch.equal(rows[key], scores):
                raise ValueError(f'Inconsistent cached correctness for {key}')
            rows[key] = scores
    return rows


def summary(rows, reference):
    fields = ['episode', 'step', 'request_id', 'dataset', 'arrival_s', 'deadline_s']
    pd.testing.assert_frame_equal(rows[fields], reference[fields], check_dtype=False, rtol=0, atol=0)
    assert not rows[['episode', 'step']].duplicated().any()
    assert rows.quality.isin([0, 1]).all()
    assert rows.rejected.isin([False, True]).all()
    assert rows.finish_s.notna().all()
    assert rows.latency_s.map(lambda value: math.isfinite(value) and value >= 0).all()
    assert (rows.latency_s + 1e-6 >= rows.finish_s - rows.arrival_s).all()
    assert (rows.loc[rows.rejected, 'quality'] == 0).all()
    on_time = rows.quality.eq(1) & rows.latency_s.le(rows.deadline_s)
    assert on_time.eq(rows.joint_satisfied).all()
    latency = sorted(rows.latency_s, reverse=True)
    tail = len(latency) / 20
    whole = math.floor(tail)
    cvar = (math.fsum(latency[:whole]) + (tail - whole) * latency[whole]) / tail
    return dict(parents=len(rows), correct_parents=int(rows.quality.sum()), on_time_correct_parents=int(on_time.sum()),
                on_time_correct_pct=round(100 * on_time.mean(), 6), strict_correct_pct=round(100 * rows.quality.mean(), 6),
                p95_s=round(latency[len(latency)-math.ceil(.95*len(latency))], 6), cvar95_s=round(cvar, 6),
                terminated=len(latency), rejected=int(rows.rejected.sum()), censored=0)


def main(folder):
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    bundle, fit, check, _, _ = load('.', 'artifacts/multinode/full_dispatch_inputs_20261028.pt', 'cpu')
    assert fit['nodes'] == check['nodes']
    registry = fit['catalog']['registry']
    indices = sorted({i for node in fit['nodes'] for i in node['instances']})
    pool = [registry[i] for i in indices]
    assert all('_bf16_' in key for key in pool)
    scores, check_scores = gather(fit), gather(check)
    assert set(scores) == set(map(tuple, bundle['fit_keys']))
    assert set(check_scores) == set(map(tuple, bundle['check_keys']))
    assert not scores.keys() & check_scores.keys()
    prompts = {}
    for dataset, field in [('gsm8k', 'question'), ('mbpp', 'text')]:
        for path in sorted((Path('data/processed') / dataset).glob('*.jsonl')):
            for line in path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                key = (dataset, row['id'])
                if key in scores or key in check_scores:
                    if key in prompts and prompts[key] != row[field]:
                        raise ValueError(f'Conflicting prompt for {key}')
                    prompts[key] = row[field]
    assert scores.keys() | check_scores.keys() == prompts.keys()
    # The existing IRT implementation caches difficulty by prompt. Keep
    # identical text from a held-out identity out of the fitting cache.
    check_text = {prompts[key].strip() for key in check_scores}
    fit_keys = [key for key in sorted(scores) if prompts[key].strip() not in check_text]
    print('fit/check unique', len(scores), len(check_scores), 'fit after text overlap guard', len(fit_keys), flush=True)
    irt = IRTRouter(pool)
    irt.fit_parameters([(prompts[key], name, bool(scores[key][i])) for key in fit_keys
                        for i, name in zip(indices, pool)])
    mix = MixLLMRouter(pool)
    # Supervised soft targets over correct models. All-incorrect rows have no positive target.
    targets = torch.stack([scores[key][indices].float() for key in fit_keys])
    keep = [j for j, values in enumerate(targets) if bool(values.any())]
    x = torch.cat([mix.embed_prompt(prompts[fit_keys[j]]) for j in keep])
    y = targets[keep]
    y = y / y.sum(dim=1, keepdim=True)
    optimizer = torch.optim.Adam(mix.gating_network.parameters(), lr=.001)
    for _ in range(20):
        for batch in torch.randperm(len(x)).split(64):
            _, logits = mix.gating_network(x[batch])
            loss = torch.nn.functional.kl_div(logits.log_softmax(1), y[batch], reduction='batchmean')
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model_path = folder / 'mixllm_section42.pt'
    torch.save(mix.gating_network.state_dict(), model_path)
    mix = MixLLMRouter(pool, checkpoint_path=model_path, evaluation_mode=True)
    reference = pd.read_parquet(folder / 'frozen_internal' / 'policy.parquet')
    assert len(reference) == sum(len(ep['request_ids']) for ep in check['episodes']['train'])
    controls = {
        'least_loaded': least_loaded, 'analytic_queue_aware': analytic,
        'irt_router_local': choose_model(irt.route, prompts),
        'mixllm_supervised_local': choose_model(mix.route, prompts),
    }
    results = {'dynaorch_historical': summary(reference, reference)}
    for name, choose in controls.items():
        rows = run_replay(check, choose)
        results[name] = summary(rows, reference)
        rows.to_parquet(folder / (name + '.parquet'), index=False)
        print(name, results[name], flush=True)
    (folder / 'matched_text_metrics.json').write_text(json.dumps({
        'fit_identities': len(scores), 'fit_identities_for_learned_baselines': len(fit_keys),
        'fit_positive_mixllm_identities': len(keep), 'check_identities': len(check_scores),
        'model_pool': pool, 'methods': results,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]))

