from pathlib import Path
import numpy as np, pandas as pd
from itertools import combinations
R=Path(__file__).resolve().parent
methods=['RSSM','MLP','Reset','Analytic']
def clustered(x,g):
 idx,uniq=pd.factorize(g)
 counts=np.bincount(idx)
 totals=np.zeros((len(uniq),x.shape[1]));np.add.at(totals,idx,x)
 rng=np.random.default_rng(20261214)
 samples=[]
 for _ in range(20):
  ix=rng.integers(len(uniq),size=(500,len(uniq)))
  samples.append(totals[ix].sum(1)/counts[ix].sum(1)[:,None])
 return np.quantile(np.vstack(samples),[.025,.975],axis=0)
out=[];contrasts=[];detail=[];cv=[]
for tag in ['original','validation','exploratory']:
 z=pd.read_csv(R/f'e1_{tag}_branches.csv')
 assert z.groupby(['episode','step']).chosen.sum().eq(1).all()
 assert z[methods+['U4','OT4','U0','tail32']].notna().all().all()
 for domain in ['shortlist','all']:
  groups=(z[z.short] if domain=='shortlist' else z).groupby(['episode','step'])
  for (epi,t),g in groups:
   assert len(g)>=2
   aa=g.aid.to_numpy()
   for metric in ['U4','OT4','U0']:
    u=g[metric].to_numpy()
    for mode in methods:
     score=g[mode].to_numpy()
     a=np.argmax(score)
     ii,jj=np.triu_indices(len(u),1)
     delta=u[ii]-u[jj]
     good=np.abs(delta)>1.e-9
     prod=np.sign(delta[good])*np.sign(score[ii][good]-score[jj][good])
     rec=dict(sample=tag,domain=domain,metric=metric,episode=epi,step=t,H=int(g.nfuture.iloc[0])+1,method=mode,n=len(u),pairs=len(prod),hits=((prod+1)/2).sum(),top=float(u[a]>=max(u)-1e-9),regret=max(u)-u[a],choice=aa[a],unique=int((u>=max(u)-1e-9).sum()==1))
     detail.append(rec)
   if tag=='original' and domain=='shortlist':
    for n in [8,16,32,64]:
     cn='RSSM' if n==32 else 'RSSM'+str(n)
     delta=g['tail'+str(n)]-g.tail256
     cv.append(dict(n=n,episode=epi,step=t,mae=delta.abs().mean(),mean= g['tail'+str(n)].mean(),agree=float(g[cn].idxmax()==g.RSSM256.idxmax()),bias=delta.mean()))
data=pd.DataFrame(detail)
data.to_csv(R/'e1_decisions.csv',index=False)
for (tag,domain,metric),sub in data.groupby(['sample','domain','metric']):
 bench=sub[sub.method=='RSSM']
 for mode in methods:
  v=sub[sub.method==mode]
  assert np.array_equal(v[['episode','step']],bench[['episode','step']])
  mat=v[['hits','pairs','top','regret']].to_numpy()
  out.append(dict(sample=tag,domain=domain,metric=metric,method=mode,n=len(v),pairs=int(v.pairs.sum()),rank_pct=100*v.hits.sum()/v.pairs.sum(),top_pct=100*v.top.mean(),unique_top_pct=100*v[v.unique==1].top.mean(),regret=v.regret.mean(),regret_full_H4=v[v.H==4].regret.mean(),identical_choices_pct=100*np.mean(v.choice.values==bench.choice.values)))
  if mode!='RSSM' and metric=='U4':
   dif=bench[['top','regret']].values-v[['top','regret']].values
   dif[:,0]*=100
   ci=clustered(dif,v.episode)
   for j,m in enumerate(['top_pp','regret']):
    contrasts.append(dict(sample=tag,domain=domain,metric=m,rssm_minus=mode,delta=dif[:,j].mean(),lo=ci[0,j],hi=ci[1,j]))
out=pd.DataFrame(out);out.to_csv(R/'e1_summary.csv',index=False)
pd.DataFrame(contrasts).to_csv(R/'e1_paired.csv',index=False)
print(out[(out.metric=='U4')].round(6).to_string(index=False))
cv=pd.DataFrame(cv);cv.to_csv(R/'cvar_by_state.csv',index=False)
cs=cv.groupby('n')[['mae','mean','bias','agree']].mean()
cs.to_csv(R/'cvar_stability.csv')
print(cs)
print('DONE ANALYSIS')
