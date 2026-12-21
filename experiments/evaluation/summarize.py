from pathlib import Path
import numpy as np,pandas as pd
from matched_text import summary
root=Path(__file__).resolve().parent
seeds=[2026,2027,2028]
arms=['paper_RSSM','paper_MLP','paper_Reset','fitopt_RSSM','fitopt_MLP','fitopt_Reset','ref_Analytic','ref_OnlineLP']
ref=pd.read_parquet(root/'ref_Analytic_0.parquet')
results=[]; series={}
for arm in arms:
 vals=[]
 for seed in ([0] if arm.startswith('ref') else seeds):
  x=pd.read_parquet(root/f'{arm}_{seed}.parquet')
  assert np.array_equal(x.load,ref.load)
  assert not x[['episode','step']].duplicated().any()
  for rho in ['all',0.6,0.9,1.2]:
   mask=np.ones(len(x),bool) if rho=='all' else np.isclose(x.load,rho)
   part=x.loc[mask]
   a=summary(part,ref.loc[mask])
   results.append(dict(arm=arm,seed=seed,rho=rho,n=len(part),OT=a['on_time_correct_pct'],ST=a['strict_correct_pct'],DV=100*(part.latency_s>15).mean(),P95=a['p95_s'],CVaR=a['cvar95_s'],utility=(part.quality-.03*part.latency_s/15).mean(),ms=part.decision_ms.mean() if 'decision_ms' in part else None,ms95=part.decision_ms.quantile(.95) if 'decision_ms' in part else None))
  vals.append(np.column_stack([100.*x.joint_satisfied,(x.quality-.03*x.latency_s/15),100.*(x.latency_s>15)]))
 series[arm]=np.mean(vals,axis=0)
d=pd.DataFrame(results)
d.to_csv(root/'closed_all.csv',index=False)
ag=d.drop(columns='seed').groupby(['arm','rho'],sort=False).mean()
ag.to_csv(root/'closed_mean.csv')
print(ag.xs('all',level='rho').round(4).to_string())
pairs=[]
for cfg in ['paper','fitopt']:
 a=cfg+'_RSSM'
 for b in ['ref_Analytic','ref_OnlineLP',cfg+'_MLP',cfg+'_Reset']+(['paper_RSSM'] if cfg=='fitopt' else []):
  pairs.append((a,b))
effects=[]
for unit,labels in [('problem',ref.dataset+'|'+ref.request_id),('episode',ref.episode),('window',ref.episode%57)]:
 if unit=='window':continue
 codes,groups=pd.factorize(labels)
 diff=np.hstack([series[a]-series[b] for a,b in pairs])
 y=np.zeros((len(groups),diff.shape[1])); np.add.at(y,codes,diff)
 w=np.bincount(codes)
 rng=np.random.default_rng(20261219)
 draws=[]
 for j in range(100):
  ix=rng.integers(len(groups),size=(100,len(groups)))
  cnt=np.zeros((len(ix),len(groups)),dtype=float)
  np.add.at(cnt,(np.arange(len(ix))[:,None],ix),1)
  draws.append((cnt@y)/(cnt@w)[:,None])
 low,high=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
 for k,(a,b) in enumerate(pairs):
  for t,metric in enumerate(['OT','utility','DV']):
   col=3*k+t
   effects.append(dict(arm=a,control=b,metric=metric,cluster=unit,n=len(groups),delta=diff.mean(0)[col],lo=low[col],hi=high[col]))
p=pd.DataFrame(effects);p.to_csv(root/'closed_effects.csv',index=False)
print(p[p.metric=='OT'].round(4).to_string(index=False))
print('DONE SUMMARY')
