import copy
import os
import subprocess
import sys

import pytest
import torch


def report():
    return dict(mode='TRAIN_only_warmstart_gate',development_scored=False,reserved_scored=False,
        progress_gate=True,selected_epoch=80,selected_training=dict(quality=dict(satisfied=True)))


def test_pipeline_grpo_budget_requires_train_qualified_warmstart():
    from wmsched_llm.multinode.probe_risk_pipeline import training_budget
    assert training_budget(report())==8
    fallback=report();fallback.update(progress_gate=False,selected_epoch=0)
    assert training_budget(fallback)==0
    for field,value in [('development_scored',True),('reserved_scored',True),('mode','validation')]:
        changed=report();changed[field]=value
        with pytest.raises(ValueError,match='TRAIN'):
            training_budget(changed)
    changed=report();changed['selected_training']['quality']['satisfied']=False
    with pytest.raises(ValueError,match='TRAIN'):
        training_budget(changed)


def test_pipeline_cli_exposes_prepared_corpora_and_optional_frozen_evaluation():
    result=subprocess.run([sys.executable,'-B','-m','wmsched_llm.multinode.probe_risk_pipeline','--help'],
        env=dict(os.environ),capture_output=True,text=True,check=False)
    assert result.returncode==0
    assert '--corpus-dir' in result.stdout and '--evaluate' in result.stdout


def test_pre_grpo_control_exports_its_own_quality_and_preserves_training_provenance():
    from wmsched_llm.multinode.probe_risk_pipeline import export_pre_grpo_control
    saved=dict(router=dict(weight=torch.tensor([2.])),initialization=dict(weight=torch.tensor([1.])),
        best_epoch=7,optimizer_steps=32,training_elapsed_s=100.,
        initialization_kind='counterfactual_warmstart',best_training_quality=dict(satisfied=False))
    quality=dict(satisfied=True,per_task={'gsm8k':{'quality':1.}})
    control=export_pre_grpo_control(saved,quality,'sourcehash')
    assert control['router']['weight'].item()==1.
    assert control['best_training_quality']==quality
    assert control['optimizer_steps']==0 and control['best_epoch']==0
    assert control['source_training_elapsed_s']==100.
    assert control['source_checkpoint_sha256']=='sourcehash'
    assert saved['best_epoch']==7 and saved['router']['weight'].item()==2.
