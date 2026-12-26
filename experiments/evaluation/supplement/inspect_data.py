import numpy as np, torch, pandas as pd, json, pathlib, os
from pathlib import Path
from wmsched_llm.multinode.full_dispatch_experiment import load
torch.set_num_threads(1)
W=Path.cwd()
V=W.parent/"dynaorch_section42_v2"
O=W.parent/"dynaorch_section42_8gNW0q"
R=Path(__file__).resolve().parent
inp='artifacts/multinode/full_dispatch_inputs_20261028.pt'
bundle,fit,check,base,_=load('.',inp,'cpu')
cf=json.loads((V/'text_s32_metadata.json').read_text())['selected_config']
def keys(data):
 return [(str(ds),str(rid)) for ep in data['episodes']['train'] for ds,rid in zip(ep['datasets'],ep['request_ids'])]
print('paths',bundle['predictor_path'],bundle['dataset_path'])
print(len(keys(fit)),len(set(keys(fit))),len(keys(check)),len(set(keys(check))),len(set(keys(fit))&set(keys(check))),len(check['episodes']['train']))
print('keys',list(bundle.keys()))
print('ep',check['episodes']['train'][0].keys())
from wmsched_llm.multinode.predictor import FrozenNodePredictor
for f in [Path(bundle['predictor_path']),*W.glob("runs/routing/matched_predictors*/predictors/*/best.pt")]:
 saved=torch.load(f,weights_only=True,map_location='cpu')
 print(f, list(saved), list(saved.get('request_quality_training',{})), saved.get('model_config',{}))
 try: x=FrozenNodePredictor(base.data,bundle['dataset_sha256'],f);print('ok')
 except Exception as e: print(str(e))
print('data',base.data.keys())
for k,v in base.data['episodes'].items():
 ids={(str(t),str(r)) for ep in v for t,r in zip(ep['datasets'],ep['request_ids'])}
 print(k,len(v),len(ids),len(set(keys(check))&ids))
print(pd.read_parquet(V/'dynaorch_s32_text.parquet').quality.value_counts()[:8])

