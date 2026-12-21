import argparse
from pathlib import Path
import json
import sys

import pandas as pd
import torch

from matched_text import run_replay, summary
from online_lp_adapted import fit_quality
from paper_controls import queue_aware
from wmsched_llm.multinode.alignment import filter_episode
from wmsched_llm.multinode.dispatch_context import frozen_context
from wmsched_llm.multinode.full_dispatch import rollout
from wmsched_llm.multinode.full_dispatch_experiment import load
from wmsched_llm.multinode.full_dispatch_train import restore


def main(folder):
    torch.set_num_threads(2)
    model_dir = Path('artifacts/multinode')
    initialization = model_dir/'dispatch_grpo_init_20261028'
    checkpoint = Path('runs/routing/dispatch_multiseed_cuda_20261028_135628_1582/jobs/exact_seed2026/attempt_001/best.pt')
    args = argparse.Namespace(root='.', inputs=str(model_dir/'full_dispatch_inputs_20261028.pt'),
        components=str(initialization/'fit_components.pt'), warmstart=str(initialization/'warmstart.pt'),
        checkpoint=str(checkpoint), device='cpu')
    context=frozen_context(args)
    _,fit,_,_,_=load(args.root,args.inputs,args.device)
    bundle,check,restored=context['bundle'],context['check'],context['restored']
    keys={(task,rid) for task,rid in bundle['check_keys'] if task=='gsm8k'}
    eligible = [part for episode in check['episodes']['train'] for part,positions in [filter_episode(episode,keys)] if positions]
    expected=sum(len(episode['request_ids']) for episode in eligible)
    assert (len(keys),expected)==(112,344)
    view=dict(check,episodes=dict(train=eligible))
    indices=sorted({idx for node in fit['nodes'] for idx in node['instances']})
    analytic=run_replay(view,queue_aware(fit_quality(fit,indices),indices))

    frozen=torch.load(checkpoint,weights_only=True,map_location='cpu')
    assert set(map(tuple,frozen['training_keys']))==set(map(tuple,bundle['fit_keys']))
    scorer,cutoffs,binary=context['scorer'],context['cutoffs'],context['binary']
    actor=restore(frozen,check,restored,scorer,cutoffs,binary,'cpu').requires_grad_(False)
    rows,_=rollout(view,restored['predictor'],scorer,cutoffs,restored['normalizer'],actor,binary,
        episodes=eligible,candidate=frozen['config']['candidate'])
    dyna=pd.DataFrame(rows)
    assert len(analytic)==len(dyna)==expected
    results=dict(analytic=summary(analytic,analytic),dynaorch_frozen=summary(dyna,analytic),
        scope='matched_gsm8k_decomposition_controls_frozen_two_node')
    analytic.to_parquet(folder/'hybrid_subset_analytic.parquet',index=False)
    dyna.to_parquet(folder/'hybrid_subset_dynaorch_frozen.parquet',index=False)
    (folder/'hybrid_subset_controls_metrics.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))

