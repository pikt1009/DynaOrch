"""TRAIN-only action/work feasibility audit; never an executable oracle router."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
import torch
import yaml

from .residual import (PROTOCOL, REQUEST_QUALITY_PROTOCOL, ResidualForecaster,
    base_predictor_digest, base_state_digest, matched_mlp_width, pack_batch)
from .matched_predictors import BUDGET_KEYS
from .routing import quality_action_mask
from .semantic import semantic_digest
from .service_quality import fit_quality_reference
from .session import MultiNodeSession
from .train import validate_dataset
from ..world_model.replay import sha256


def work_bound(costs, quality, allowed, tasks, reference_actions):
    """Exact finite assignment bound with per-task integer quality constraints."""
    costs, quality, allowed = np.asarray(costs), np.asarray(quality), np.asarray(allowed)
    tasks, reference = np.asarray(tasks), np.asarray(reference_actions)
    if (costs.ndim!=2 or costs.size==0 or quality.shape!=costs.shape or allowed.shape!=costs.shape
            or tasks.shape!=(len(costs),) or reference.shape!=(len(costs),)
            or allowed.dtype!=bool or not np.isfinite(costs).all() or (costs<0).any()
            or not np.isfinite(quality).all() or not np.isin(quality,[0.,1.]).all()
            or not np.issubdtype(reference.dtype,np.integer)
            or (reference<0).any() or (reference>=costs.shape[1]).any()
            or not allowed.any(1).all()):
        raise ValueError('Invalid authorized work/quality assignment contract')
    n,a=costs.shape
    if not allowed[np.arange(n),reference].all() or any(not isinstance(t,str) or not t for t in tasks):
        raise ValueError('Reference actions must be legal and tasks explicitly named')
    names=sorted(set(tasks))
    required={task:int(quality[np.arange(n),reference][tasks==task].sum()) for task in names}
    rows=list(np.repeat(np.arange(n),a))
    cols=list(np.arange(n*a))
    values=[1.]*(n*a)
    for index,task in enumerate(names):
        chosen=np.flatnonzero(np.repeat(tasks==task,a))
        rows.extend([n+index]*len(chosen));cols.extend(chosen.tolist())
        values.extend(quality.ravel()[chosen].astype(float).tolist())
    matrix=coo_matrix((values,(rows,cols)),shape=(n+len(names),n*a)).tocsc()
    lower=np.r_[np.ones(n),[required[t] for t in names]]
    upper=np.r_[np.ones(n),np.full(len(names),np.inf)]
    solution=milp(costs.ravel().astype(float),integrality=np.ones(n*a),
        bounds=Bounds(np.zeros(n*a),allowed.ravel().astype(float)),
        constraints=LinearConstraint(matrix,lower,upper),
        options={'time_limit':60.,'mip_rel_gap':0.})
    if not solution.success:
        raise RuntimeError('Exact work-bound solve did not complete: '+solution.message)
    assignment=solution.x.reshape(n,a).argmax(1)
    if (not allowed[np.arange(n),assignment].all()
            or not np.allclose(solution.x.reshape(n,a).sum(1),1.,atol=1e-6)
            or not np.allclose(solution.x,np.round(solution.x),atol=1e-6)):
        raise RuntimeError('Solver returned an invalid integer assignment')
    achieved={task:int(quality[np.arange(n),assignment][tasks==task].sum()) for task in names}
    if any(achieved[t]<required[t] for t in names):
        raise RuntimeError('Solver violated a strict task quality count')
    reference_work=float(costs[np.arange(n),reference].sum())
    minimum=float(costs[np.arange(n),assignment].sum())
    return dict(optimal=True,minimum_work_s=minimum,reference_work_s=reference_work,
        work_reduction_pct=100*(reference_work-minimum)/reference_work if reference_work else 0.,
        required_correct=required,achieved_correct=achieved,
        oracle_is_executable_policy=False,assignment_exported=False,
        objective='measured service plus network, with queues/probes/decision overhead excluded',
        caveat='Label-informed diagnostic lower bound; not attainable quality, latency or scheduling evidence.')


def train_view(data):
    """Reuse contract validation without inspecting the original held-out payload."""
    view=dict(data)
    view['batches']={key:data['batches']['train'] for key in ('train','validation')}
    view['episodes']={key:data['episodes']['train'] for key in ('train','validation')}
    validate_dataset(view,view['config'])
    return view


def checkpoint(data, dataset_hash, path, *, require_quality=False):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    expected=dict(dataset_sha256=dataset_hash,contract_hash=data['contract_hash'],
        state_names=data['state_names'],actions=data['actions'],
        quality_anchor='unique_training_task_candidate_prevalence',
        prediction_protocol='prior_mean_then_assimilate_telemetry_v1')
    if saved.get('protocol')!=PROTOCOL or saved.get('binding')!=expected:
        raise ValueError('Frozen TRAIN audit predictor binding mismatch')
    quality=saved['model_config'].get('quality_action_dim',0)
    metadata=saved.get('request_quality_training',{})
    if require_quality and quality!=len(data['actions']):
        raise ValueError('TRAIN mask audit requires the bound frozen request quality head')
    if require_quality and (saved['model_config'].get('kind')!='rssm'
            or saved['model_config'].get('history_mode')!='carry'):
        raise ValueError('Primary reference must be a carry-history RSSM')
    if quality and (metadata.get('protocol')!=REQUEST_QUALITY_PROTOCOL
            or metadata.get('base_state_sha256')!=base_state_digest(saved['model'])
            or metadata.get('base_predictor_sha256')!=base_predictor_digest(saved)):
        raise ValueError('Frozen predictor quality/base integrity mismatch')
    model=ResidualForecaster(**saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'])
    return saved,model


@torch.no_grad()
def audit(data,dataset,quality_checkpoint,*,routing_config=None,comparison_checkpoints=None):
    view=train_view(data)
    for ep in view['episodes']['train']:
        quality=ep['quality']
        if not torch.isfinite(quality).all() or ((quality<0)|(quality>1)).any():
            raise ValueError('TRAIN raw test scores must be finite and in range [0, 1]')
    data_hash=sha256(dataset)
    saved,model=checkpoint(view,data_hash,quality_checkpoint,require_quality=True)
    config=dict(routing_config or dict(enable_probe=True,quality_guard=True,
                                       quality_guard_scope='predicted_runner_up'))
    if not config.get('quality_guard'):
        raise ValueError('Current quality guard must remain enabled in the audit')
    if (config.get('quality_guard_scope')!='predicted_runner_up'
            or config.get('probe_mode','legacy')!='legacy'):
        raise ValueError('Audit requires the predicted_runner_up scope and legacy probe protocol')
    bank=saved.get('request_quality_semantics')
    semantic_index={}
    if model.request_quality.semantic_dim:
        if (bank is None or semantic_digest(bank)!=saved['request_quality_training'].get('semantic_sha256')
                or bank['stage1_sha256']!=view['provenance'].get('stage1_sha256')):
            raise ValueError('Frozen TRAIN semantic content/encoder binding mismatch')
        semantic_index={(task,request):i for i,(task,phase,request) in enumerate(bank['keys']) if phase=='train'}
        if len(semantic_index)!=sum(key[1]=='train' for key in bank['keys']):
            raise ValueError('Duplicate TRAIN semantic keys')
    costs,qualities,raw_masks,guard_masks,tasks,references=[],[],[],[],[],[]
    patterns=Counter();unique=set();request_count=0
    reference=fit_quality_reference(view)
    for ep in view['episodes']['train']:
        session=MultiNodeSession(ep,view['catalog'],view['nodes'],view['config'])
        while not session.env.done:
            t=session.env.cursor
            session.begin_decision(enable_probe=config.get('enable_probe',True))
            state=session.state();task=ep['datasets'][t];request=ep['request_ids'][t]
            features=torch.cat((state[6:9],state[12:17]))
            if model.request_quality.semantic_dim:
                index=semantic_index.get((task,request))
                if index is None:
                    raise ValueError('Current TRAIN request has no frozen prompt semantic vector')
                vector=bank['embeddings'][index]
                if (vector.shape!=(model.request_quality.semantic_dim,) or not torch.isfinite(vector).all()
                        or not torch.isclose(vector.norm(),vector.new_tensor(1.),atol=1e-4)):
                    raise ValueError('Invalid TRAIN semantic vector')
                features=torch.cat((features,vector))
            q=model.request_quality.logits(features).sigmoid();q[-1]=0.
            raw=session.mask()
            guarded,_=quality_action_mask(session,view,dict(quality_prob=q),config)
            prior=torch.tensor(view['quality_baseline'][task])
            action=int(prior.masked_fill(~raw,-torch.inf).argmax())
            if not guarded[action]:
                raise RuntimeError('Current guard removed the frozen quality reference')
            work=[];truth=[]
            for item in session.actions:
                if item['kind']=='reject':
                    work.append(0.);truth.append(0.)
                else:
                    node=session.nodes[item['node_index']];a=item['registry_index']
                    work.append(float(ep['inference_s'][t,a])*node['service_multiplier']+node['network_rtt_s'])
                    truth.append(float(ep['quality'][t,a]>=1-1e-9))
            costs.append(work);qualities.append(truth);raw_masks.append(raw.numpy());guard_masks.append(guarded.numpy())
            tasks.append(task);references.append(action);patterns[str(guarded.nonzero().flatten().tolist())]+=1
            unique.add((task,request));request_count+=1
            session.step(action)
    costs,qualities=np.asarray(costs),np.asarray(qualities)
    raw_masks,guard_masks=np.asarray(raw_masks),np.asarray(guard_masks)
    bounds={name:work_bound(costs,qualities,mask,tasks,references)
            for name,mask in (('authorized',raw_masks),('guarded',guard_masks))}
    for task,n in reference['counts'].items():
        required=round(reference['targets'][task]*n)
        if bounds['authorized']['required_correct'][task]!=required:
            raise RuntimeError('Audit changed the training-defined same-stream quality floor')
    batch=pack_batch(view,'train');truth=batch['latency_s']
    predictions=model(batch,saved['normalization'],latency_only=True)['latency_s']
    forecasts=dict(analytic_queue_anchor=dict(mae_s=float((batch['baseline_s']-truth).abs().mean())))
    forecasts['rssm']=dict(mae_s=float((predictions-truth).abs().mean()))
    if model.kind=='rssm':
        reset=copy.deepcopy(model);reset.history_mode='reset'
        altered=reset(batch,saved['normalization'],latency_only=True)['latency_s']
        forecasts['same_weights_history_reset']=dict(mae_s=float((altered-truth).abs().mean()),
            prediction_abs_change_mean_s=float((altered-predictions).abs().mean()),
            scope='Sensitivity of the same weights, not a separately trained reset baseline')
    for name,path in (comparison_checkpoints or {}).items():
        other,network=checkpoint(view,data_hash,path)
        cfg=other['model_config'];base=saved['model_config']
        if (name not in ('mlp_capacity','rssm_reset')
                or cfg['kind']!=('mlp' if name=='mlp_capacity' else 'rssm')
                or cfg['history_mode']!=('carry' if name=='mlp_capacity' else 'reset')
                or any(cfg[key]!=base[key] for key in ('feature_dim','feedback_dim','latent_dim','residual_scale_s'))):
            raise ValueError('Named forecast control kind/history/feature contract mismatch')
        if any(key not in saved['config'] or key not in other['config']
                or saved['config'][key] is None or saved['config'][key]!=other['config'][key]
                for key in BUDGET_KEYS):
            raise ValueError('Named forecast control training budget/seed mismatch')
        width=(matched_mlp_width(cfg['feature_dim'],cfg['feedback_dim'],
                hidden_dim=base['hidden_dim'],latent_dim=base['latent_dim'])
                if name=='mlp_capacity' else base['hidden_dim'])
        if (cfg['hidden_dim']!=width or (name=='mlp_capacity'
                and other['config'].get('capacity_match_mlp') is not True)):
            raise ValueError('Named forecast control capacity mismatch')
        result=network(batch,other['normalization'],latency_only=True)['latency_s']
        forecasts[name]=dict(mae_s=float((result-truth).abs().mean()))
    singleton=int((guard_masks.sum(1)==1).sum())
    return dict(protocol='train_only_quality_work_opportunity_v1',split='train',
        validation_evaluated=False,weights_updated=False,quality_floor_changed=False,
        score_contract='raw unit-test fraction mapped to strict success >= 1-1e-9, matching ResidentNodeEnvironment',
        requests=request_count,unique_requests=len(unique),reference=reference,
        singleton_requests=singleton,singleton_pct=100*singleton/request_count,
        guard_patterns=dict(patterns),bounds=bounds,forecast_training_fit=forecasts,
        gpu_retraining_justified=False,
        retraining_gate='A label-informed work bound and in-sample forecast fit cannot authorize new GPU training.',
        scope='Reference-policy TRAIN states with current probe configuration; not the learned policy trajectory.',
        limitations=['No oracle decisions exported or used by an executable router.',
            'Work bound excludes queues, probes and overhead; it is not a joint-satisfaction upper bound.',
            'Frozen predictors were fitted/selected previously; TRAIN forecast errors are in-sample, not internal held-out validation.',
            'Keep strict quality floors; a new runtime action rule needs separate TRAIN-only calibration and prospective evaluation.'])


def run(args):
    output=Path(args.out_dir)
    if output.exists():
        raise FileExistsError('Never overwrite an opportunity audit')
    started=time.perf_counter()
    paths=[Path(args.dataset),Path(args.quality_checkpoint),Path(args.config)]
    comparisons={name:path for name,path in (('mlp_capacity',args.mlp_checkpoint),('rssm_reset',args.reset_checkpoint)) if path}
    paths.extend(Path(p) for p in comparisons.values())
    hashes={str(p):sha256(p) for p in paths}
    data=torch.load(args.dataset,map_location='cpu',weights_only=True)
    torch.set_num_threads(data['config']['cpu_threads'])
    config=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if config.get('dataset_sha256') and config['dataset_sha256']!=hashes[str(Path(args.dataset))]:
        raise ValueError('Routing configuration replay binding mismatch')
    report=audit(data,args.dataset,args.quality_checkpoint,routing_config=config,comparison_checkpoints=comparisons)
    if any(sha256(p)!=value for p,value in hashes.items()):
        raise RuntimeError('Read-only audit source changed')
    report.update(inputs=hashes,device='cpu',elapsed_s=time.perf_counter()-started)
    output.mkdir(parents=True)
    (output/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--quality-checkpoint',required=True)
    parser.add_argument('--config',default='configs/multinode_routing_predicted_runner_up_matched.yaml')
    parser.add_argument('--mlp-checkpoint')
    parser.add_argument('--reset-checkpoint')
    parser.add_argument('--out-dir',required=True)
    return parser


if __name__=='__main__':
    print(json.dumps(run(build_parser().parse_args()),indent=2))
