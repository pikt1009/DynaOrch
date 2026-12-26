from pathlib import Path
import run_spe_real_s2_quant_swap as q, pandas as pd, numpy as np, json, torch
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
meta=json.loads((q.OUTDIR/'real_s2_quant_swap_d20.json').read_text())
q.DEADLINE_S=meta['deadline_s']
q.RATE_TEXT_POST=meta['rate_text_post']
tf,tc,vf,vc,hw=q.build_quant_pools()
rows=[]; effects=[]
for cohort,seeds in [('original',range(20)),('replication',range(200,300))]:
 for seed in seeds:
  trace=q.gen_trace(seed,tc,vc)
  for r in ['Analytic','DynaOrch']:
   for m in ['Fixed','Quant-CostAware']:
    stats=q.sim_quant_trace(trace,tf,hw,r,m,seed,eps_mig=meta['best_eps_mig'])
    rows.append(dict(cohort=cohort,seed=seed,router=r,mode=m,**stats))
 df=pd.DataFrame(rows)
 df.to_csv(root/'e3_traces.csv',index=False)
 sub=df[df.cohort==cohort]
 print(cohort,sub.groupby(['router','mode'])[['post_ot_pct','p95_s','switches']].mean())
 for metric in ['post_ot_pct','p95_s']:
  p=sub.pivot(index='seed',columns=['router','mode'],values=metric)
  d,a=[p[r]['Quant-CostAware']-p[r]['Fixed'] for r in ['DynaOrch','Analytic']]
  for name,diff in [('Dyna_gain',d),('Analytic_gain',a),('interaction',d-a),('quant_router_gap',p['DynaOrch']['Quant-CostAware']-p['Analytic']['Quant-CostAware'])]:
   est,lo,hi=q.boot_ci(diff.to_numpy())
   effects.append(dict(cohort=cohort,n=len(diff),metric=metric,contrast=name,mean=est,lo=lo,hi=hi))
   if name=='interaction': print(metric,est,lo,hi)
 pd.DataFrame(effects).to_csv(root/'e3_effects.csv',index=False)
print('DONE E3')
