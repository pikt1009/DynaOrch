from e1 import *
from wmsched_llm.multinode.heldout_policy import extend_test_semantics
from collections import Counter
frozen=Path(os.environ['F'])/'test_workload.pt'
hold=torch.load(frozen,weights_only=True,map_location='cpu')
assert hold['original_dataset_sha256']==bundle['dataset_sha256']
test=dict(check,episodes={'train':hold['episodes']})
terms=set(keys(test))
assert len(terms)==1819 and len(keys(test))==5457 and not terms&(bt|kv|kc|kt)
assert set(Counter(keys(test)).values())=={3}
print('TEST OK',len(terms),len(keys(test)), len(test['episodes']['train']),Counter(t for t,i in terms))
cfgs={'paper':cf,'fitopt':json.loads((R/'exploratory_config.json').read_text())}
print(cfgs)
(R/'protocol.json').write_text(json.dumps(dict(test_unique=len(terms),n=5457,overlap=0,seed=[2026,2027,2028],configs=cfgs,sha=sha256(frozen.read_bytes()).hexdigest(),note='Previously evaluated heldout set. Same frozen RSSM-trained proposer. Seeds vary rollout noise, not predictors.'),indent=2))
def run(job):
 name,model,seed=job
 if model in ('Analytic','OnlineLP'):
  df=run_replay(test,ana if model=='Analytic' else OnlineLP(indices,rg))
 else:
  df=evaluate_s32(test,ext[model],norm,cal[model],node,reg,cfgs[name],actor=actor,K=3,seed=seed)[0]
 assert list(zip(df.dataset,df.request_id))==keys(test)
 assert np.allclose(df.deadline_s,15) and np.isfinite(df.latency_s).all() and set(df.quality)<=set([0,1])
 df['load']=df.episode.map({j:float(e['offered_load']) for j,e in enumerate(hold['episodes'])})
 tag=f'{name}_{model}_{seed}'
 df.to_parquet(R/(tag+'.parquet'),index=False)
 print(tag,len(df),metrics(df).mean(0),flush=True)
 return tag
if __name__=='__main__':
 ctx=multiprocessing.get_context('fork')
 with ctx.Pool(2) as pool:
  cal=dict(zip(['MLP','Reset'],pool.map(calib_fn,['MLP','Reset'])))
 cal['RSSM']=state['cal']
 ext={m:extend_test_semantics(p,hold['semantics']) for m,p in pbase.items()}
 jobs=[('ref',n,0) for n in ('Analytic','OnlineLP')]+[(a,b,c) for c in (2026,2027,2028) for a in cfgs for b in pbase]
 with ctx.Pool(7) as pool: print(pool.map(run,jobs,chunksize=1))
 print('DONE CLOSED')
