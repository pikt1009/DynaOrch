from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from matched_text import run_replay, summary, target
from online_lp_adapted import fit_quality
from wmsched_llm.multinode.full_dispatch_experiment import load


def least_loaded(session, actions, key):
    estimates = session.env.estimates()
    return min(actions, key=lambda a: (float(session.env.node_state(target(session, a)[0])[1]),
                                       estimates[target(session, a)], a))


def queue_aware(regressions, indices):
    def choose(session, actions, key):
        context = session.env.episode['context'][session.env.cursor]
        deadline = float(context[9])
        mean, scale, weights, offset = regressions[key[0]]
        probabilities = expit(np.r_[1, (context[7:9].numpy()-mean)/scale] @ weights + offset)
        estimates = session.env.estimates()
        def rank(a):
            node, index = target(session, a)
            eta = estimates[node, index]
            quality = probabilities[indices.index(index)]
            on_time = expit((deadline-eta)/max(.5, .1*deadline))
            return quality * on_time, -eta, -a
        return max(actions, key=rank)
    return choose


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = Path(sys.argv[1])
    _, fit, check, _, _ = load('.', 'artifacts/multinode/full_dispatch_inputs_20261028.pt', 'cpu')
    indices = sorted({i for n in fit['nodes'] for i in n['instances']})
    reference = pd.read_parquet(folder / 'frozen_internal' / 'policy.parquet')
    controls = {'least_loaded_wait': least_loaded,
                'analytic_quality_queue': queue_aware(fit_quality(fit, indices), indices)}
    results = {}
    for name, choose in controls.items():
        rows = run_replay(check, choose)
        results[name] = summary(rows, reference)
        rows.to_parquet(folder / (name + '.parquet'), index=False)
    (folder / 'paper_controls_metrics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

