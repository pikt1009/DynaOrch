"""Bound TRAIN warmstart, optional GRPO and separate frozen development controls."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch

from .alignment import file_hash
from .probe_risk_grpo import checkpoint_binding
from .probe_risk_grpo_gate import run as run_grpo_gate
from .probe_risk_train import load_inputs,run as run_frozen
from .probe_risk_warmstart_gate import run as run_warmstart_gate


def training_budget(report):
    if (report.get('mode')!='TRAIN_only_warmstart_gate'
            or report.get('development_scored') is not False or report.get('reserved_scored') is not False
            or type(report.get('progress_gate')) is not bool
            or report['selected_training']['quality'].get('satisfied') is not True
            or (report['progress_gate'] and report['selected_epoch']<=0)
            or (not report['progress_gate'] and report['selected_epoch']!=0)):
        raise ValueError('GRPO budget requires a consistent TRAIN-only quality-qualified warmstart report')
    return 8 if report['progress_gate'] else 0


def export_pre_grpo_control(saved,initial_quality,source_checkpoint_sha256):
    initial=copy.deepcopy(saved)
    initial['router']=copy.deepcopy(saved['initialization'])
    initial.update(best_epoch=0,optimizer_steps=0,best_training_quality=copy.deepcopy(initial_quality),
        selected_stage=('counterfactual_warmstart'
            if saved.get('initialization_kind')=='counterfactual_warmstart' else 'risk_initializer'),
        training_elapsed_s=0.,source_training_elapsed_s=saved['training_elapsed_s'],
        export_protocol='pre_GRPO_control_v1',source_checkpoint_sha256=source_checkpoint_sha256)
    initial['binding']=checkpoint_binding(initial)
    return initial


def run(args):
    began=time.perf_counter();torch.set_num_threads(4)
    root=Path(args.root).resolve();out=Path(args.out_dir).resolve()
    artifact,_,_,_=load_inputs(root,args.initializer,args.device)
    corpus_dir=Path(args.corpus_dir).resolve()
    sources=[corpus_dir/f'fold_{fold}'/'train_branches.pt' for fold in range(3)]
    if not all(source.is_file() for source in sources):
        raise FileNotFoundError('Prepared TRAIN branch corpus required for every fold')
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(mode='TRAIN_warmstart_then_shared_prefix_GRPO',device=args.device,
        initializer_sha256=file_hash(args.initializer),corpus_sha256=[file_hash(p) for p in sources],
        reserved_scored=False,warmstart_reused=bool(args.reuse_warmstart_dir),
        development_evaluation_requested=args.evaluate)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    reports=[];all_initial=True
    for fold,source in enumerate(sources):
        warm_folder=out/'warmstart'/f'fold_{fold}'
        if args.reuse_warmstart_dir:
            original=Path(args.reuse_warmstart_dir)/f'fold_{fold}'
            warm_folder.mkdir(parents=True)
            for name in ('selected.pt','summary.json','protocol.json'):
                shutil.copy2(original/name,warm_folder/name)
            warm_report=json.loads((warm_folder/'summary.json').read_text(encoding='utf-8'))
        else:
            run_warmstart_gate(SimpleNamespace(root=str(root),initializer=args.initializer,
                corpus=str(source),fold=fold,device=args.device,out_dir=str(warm_folder)))
            warm_report=json.loads((warm_folder/'summary.json').read_text(encoding='utf-8'))
        epochs=training_budget(warm_report)
        candidate=torch.load(warm_folder/'selected.pt',weights_only=True,map_location='cpu')
        if (candidate.get('binding')!=checkpoint_binding(candidate) or candidate.get('fold')!=fold
                or candidate.get('initializer_binding')!=artifact['binding']
                or candidate.get('source_corpus_sha256')!=file_hash(source)
                or candidate.get('selected_warmstart_epoch')!=warm_report['selected_epoch']
                or candidate.get('train_progress_gate')!=warm_report['progress_gate']):
            raise ValueError('Warmstart source/report/fold binding mismatch')
        gate_folder=out/'grpo'/f'fold_{fold}'
        run_grpo_gate(SimpleNamespace(root=str(root),initializer=args.initializer,fold=fold,
            device=args.device,out_dir=str(gate_folder),epochs=epochs,
            warmstart=str(warm_folder/'selected.pt') if epochs else None))
        gate_report=json.loads((gate_folder/'summary.json').read_text(encoding='utf-8'))
        checkpoint=gate_folder/'policy'/'best.pt'
        saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
        target=out/'checkpoints'/f'fold_{fold}'/'best.pt';target.parent.mkdir(parents=True)
        shutil.copy2(checkpoint,target)
        initial=export_pre_grpo_control(saved,gate_report['initial_train']['quality'],file_hash(checkpoint))
        initial_path=out/'warmstart_checkpoints'/f'fold_{fold}'/'best.pt'
        initial_path.parent.mkdir(parents=True);torch.save(initial,initial_path)
        identical=all(torch.equal(saved['router'][key],value) for key,value in initial['router'].items())
        all_initial=all_initial and identical
        record=dict(fold=fold,warmstart_progress=bool(epochs),warmstart_selected_epoch=warm_report['selected_epoch'],
            grpo_epochs=epochs,grpo_best_epoch=saved['best_epoch'],
            selected_stage=gate_report['selected_stage'],frozen_decisions_match=gate_report['frozen_decisions_match'],
            equals_pre_GRPO_weights=identical,checkpoint_sha256=file_hash(target))
        reports.append(record);print(json.dumps(record),flush=True)
    evaluation=None;warm_evaluation=None
    if args.evaluate and any(report['warmstart_progress'] for report in reports):
        common=dict(root=str(root),initializer=args.initializer,device=args.device,epochs=8,
            grouping='shared_prefix',evaluate_only=True)
        evaluation=run_frozen(SimpleNamespace(**common,checkpoint_dir=str(out/'checkpoints'),
            out_dir=str(out/'development_frozen')))
        if all_initial:
            warm_evaluation=dict(reused_full_evaluation=True,
                reason='All selected policy tensors equal their pre-GRPO controls',
                results=evaluation['results']['grpo'])
        else:
            control=run_frozen(SimpleNamespace(**common,checkpoint_dir=str(out/'warmstart_checkpoints'),
                out_dir=str(out/'warmstart_development_frozen')))
            warm_evaluation=dict(reused_full_evaluation=False,results=control['results']['grpo'])
    result=dict(protocol=protocol,folds=reports,development=evaluation,warmstart_control=warm_evaluation,
        evaluation_skipped=(not args.evaluate or evaluation is None),reserved_scored=False,
        elapsed_s=time.perf_counter()-began,cuda_verified_locally=False,
        qualified=bool(evaluation and evaluation['qualified']))
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key not in ('development','warmstart_control')},indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--initializer',required=True)
    parser.add_argument('--corpus-dir',required=True);parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--reuse-warmstart-dir');parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--out-dir',required=True)
    run(parser.parse_args())
