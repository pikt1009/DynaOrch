import math
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from matched_text import run_replay, summary, target
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.routing.service_time import estimate_service_s


def fit_quality(data, indices):
    rows = {}
    for ep in data['episodes']['train']:
        for t, key in enumerate(zip(ep['datasets'], ep['request_ids'])):
            rows[key] = (ep['context'][t, 7:9].numpy(), ep['quality'][t, indices].ge(1-1e-9).numpy())
    regressions = {}
    for dataset in sorted({key[0] for key in rows}):
        keys = [key for key in sorted(rows) if key[0] == dataset]
        # Split by identity. Holdout outcomes are used only to calibrate the intercept.
        train = [rows[key] for j, key in enumerate(keys) if j % 5 != 0]
        calibration = [rows[key] for j, key in enumerate(keys) if j % 5 == 0]
        x, y = (np.stack(z) for z in zip(*train))
        val_x, val_y = (np.stack(z) for z in zip(*calibration))
        mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        train_design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
        val_design = np.column_stack((np.ones(len(val_x)), (val_x - mean) / scale))
        weights = np.zeros((3, len(indices)))
        for _ in range(300):
            error = expit(train_design @ weights) - y
            weights -= .2 * (train_design.T @ error / len(y) + np.array([[0], [.01], [.01]]) * weights)
        offset = np.zeros(len(indices))
        target_mean = (val_y.sum(axis=0) + .5) / (len(val_y) + 1)
        logits = val_design @ weights
        for _ in range(300):
            offset -= .4 * (expit(logits + offset).mean(axis=0) - target_mean)
        regressions[dataset] = mean, scale, weights, offset
    return regressions


class OnlineLP:
    # Each resident instance is a dispatch target. Instances on the same
    # logical node share a server-time resource in this serial replay.
    def __init__(self, indices, calibrator):
        self.indices = {index: j for j, index in enumerate(indices)}
        self.calibrator = calibrator

    def __call__(self, session, actions, key):
        env = session.env
        t = env.cursor
        if t == 0:
            self.history = []
            self.prices = np.zeros(len(session.nodes))
            self.rng = np.random.default_rng(2026)
            self.margin_fallbacks = getattr(self, 'margin_fallbacks', 0)
        context = env.episode['context'][t]
        deadline = float(context[9])
        # Fixed rolling budget and resource units. Use only past arrivals.
        horizon = 10.0
        arrivals = env.episode['arrivals'][:t+1]
        expected = max(1, int((arrivals >= env.now-horizon).sum()))
        wait = np.array([float(env.node_state(n)[1]) for n in range(len(session.nodes))])
        scarcity = np.maximum(horizon-wait, 0.0) / (horizon * expected)
        for _ in range(4):
            if not self.history:
                break
            batch = self.rng.choice(len(self.history), min(16, len(self.history)), replace=False)
            gradient = scarcity.copy()
            for j in batch:
                reward, column = self.history[j]
                if reward > column @ self.prices:
                    gradient -= column / len(batch)
            self.prices = np.maximum(0, self.prices - .5 * gradient)
        mean, scale, weights, offset = self.calibrator[key[0]]
        quality = expit(np.r_[1, (context[7:9].numpy()-mean)/scale] @ weights + offset)
        service = estimate_service_s(context, session.catalog)
        estimates = env.estimates()
        columns, margins = {}, {}
        for action in actions:
            node, index = target(session, action)
            column = np.zeros(len(session.nodes))
            column[node] = float(service[index]) * session.nodes[node]['service_multiplier'] / horizon
            eta = estimates[node, index]
            reward = float(quality[self.indices[index]]) * (.1 + .9 * expit((deadline-eta)/max(.5, .1*deadline)))
            columns[action] = reward, column
            margins[action] = reward - column @ self.prices
        best = max(actions, key=lambda action: (margins[action], -estimates[target(session, action)], -action))
        self.history.append(columns[best])
        self.history = self.history[-64:]
        if margins[best] <= 0:
            # The shared replay requires dispatch when any target is allowed.
            self.margin_fallbacks += 1
            return min(actions, key=lambda action: (estimates[target(session, action)], action))
        return best


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = Path(sys.argv[1])
    _, fit, check, _, _ = load('.', 'artifacts/multinode/full_dispatch_inputs_20261028.pt', 'cpu')
    indices = sorted({i for node in fit['nodes'] for i in node['instances']})
    router = OnlineLP(indices, fit_quality(fit, indices))
    reference = pd.read_parquet(folder / 'frozen_internal' / 'policy.parquet')
    rows = run_replay(check, router)
    result = summary(rows, reference)
    result['nonpositive_margin_fallbacks'] = router.margin_fallbacks
    rows.to_parquet(folder / 'online_lp_adapted.parquet', index=False)
    (folder / 'online_lp_metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))

