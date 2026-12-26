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

from hashlib import sha256
ref=pd.read_parquet(V/'dynaorch_s32_text.parquet')
assert len(ref)==413 and list(zip(ref.dataset,ref.request_id))==keys(check)
kt=set(keys(fit));kc=set(keys(check));bt=set(keys(base.data))
vdata=dict(check,episodes={'train':base.data['episodes']['validation']})
kv=set(keys(vdata))
meta=torch.load(bundle['predictor_path'],weights_only=True,map_location='cpu')['request_quality_training']
audit=dict(fit_ids=len(kt),fit_n=len(keys(fit)),check_ids=len(kc),check_n=len(ref),intersection=len(kt&kc),base_train=len(bt),base_overlap=len(bt&kc),quality_refit=meta['refitted_on_all_train'],base_validation_n=len(keys(vdata)),base_validation_ids=len(kv),validation_overlap=len(kv&bt),episodes=ref.episode.nunique(),upstream_note=bundle['provenance'],predictor_sha=bundle['predictor_sha256'],data_sha=bundle['dataset_sha256'])
print(audit)
assert not kt&kc and not bt&kv
(R/'e2_split.json').write_text(json.dumps(audit,indent=2))
def metrics(x):
 q=(x.quality.to_numpy()>=1-1e-9).astype(float)
 l=x.latency_s.to_numpy()
 return np.stack([100*q*(l<=15),q-.03*l/15,100*(l>15)],1)
def cluster(arr,ids):
 idx,u=pd.factorize(ids)
 counts=np.bincount(idx)
 totals=np.zeros((len(u),arr.shape[1]))
 np.add.at(totals,idx,arr)
 rng=np.random.default_rng(20261214)
 samples=[]
 for _ in range(40):
  ix=rng.integers(len(u),size=(500,len(u)))
  samples.append(totals[ix].sum(1)/counts[ix].sum(1)[:,None])
 return np.quantile(np.vstack(samples),[.025,.975],axis=0),len(u)
def compare(df,baselines,tag):
 out=[]
 for name,x in baselines.items():
  for col in ['dataset','request_id','episode','step','deadline_s']:
   assert np.array_equal(df[col].to_numpy(),x[col].to_numpy()),(name,col)
  assert np.allclose(df.arrival_s,x.arrival_s) and np.allclose(df.deadline_s,15)
  a,b=metrics(df),metrics(x)
  for unit,ids in [('problem',df.dataset+'|'+df.request_id),('episode',df.episode)]:
   ci,k=cluster(a-b,ids)
   for j,m in enumerate(['OT_pp','U','DV_pp']):
    out.append(dict(sample=tag,baseline=name,cluster=unit,n_clusters=k,metric=m,dyna=a[:,j].mean(),baseline_mean=b[:,j].mean(),delta=(a-b)[:,j].mean(),lo=ci[0,j],hi=ci[1,j]))
 z=pd.DataFrame(out)
 z.to_csv(R/('e2_'+tag+'.csv'),index=False)
 print(z[(z.metric=='OT_pp')|(z.baseline.isin(['Analytic','OnlineLP'])&(z.metric=='U'))].round(5).to_string(index=False))
if __name__=='__main__':
 files=dict(Analytic='analytic_quality_queue',OnlineLP='online_lp_adapted',LeastLoaded='least_loaded_wait',IRT='irt_router_local',MixLLM='mixllm_supervised_local',BEST='best_route_adapted')
 compare(ref,{k:pd.read_parquet(O/(v+'.parquet')) for k,v in files.items()},'original')
 print('validation',len(vdata['episodes']['train']),vdata['episodes']['train'][0]['context'][:,9].unique(),set(keys(vdata))<=set(base.semantic_index))
 print('DONE E2')
