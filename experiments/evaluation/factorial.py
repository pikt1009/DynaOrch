from pathlib import Path
import inspect,json,pandas as pd,numpy as np,torch
import run_spe_real_s2_quant_swap as q
R=Path(__file__).resolve().parent
torch.set_num_threads(1)
m=json.loads((q.OUTDIR/'real_s2_quant_swap_d20.json').read_text())
q.DEADLINE_S=m['deadline_s']
q.RATE_TEXT_POST=m['rate_text_post']
assert (q.DEADLINE_S,q.RATE_TEXT_POST,m['best_eps_mig'])==(20,.34,0)
tf,tc,vf,vc,hw=q.build_quant_pools()
for x in tf+tc:
 for k in ('est_svc','est_qual'):
  x[k+'_ana']=x[k+'_dyna'].copy()
# A tighter control: retain all risk scoring, dual and bias, omit future arrivals only.
s=inspect.getsource(q.sim_quant_trace)
assert s.count('for h in range(4):')==1 and s.count('np.zeros((16, 5))')==2
ns=vars(q).copy()
exec(s.replace('for h in range(4):','for h in range(0):').replace('np.zeros((16, 5))','np.zeros((16, 1))'),ns)
rows=[];effects=[]
for cohort,seeds in [('replication',range(200,300)),('new',range(300,400))]:
 for seed in seeds:
  tr=q.gen_trace(seed,tc,vc)
  for label in ['Myopic','Lookahead','H1risk']:
   for mode in ['Fixed','Quant-CostAware']:
    sim=ns['sim_quant_trace'] if label=='H1risk' else q.sim_quant_trace
    a=sim(tr,tf,hw,'Analytic' if label=='Myopic' else 'DynaOrch',mode,seed,eps_mig=0)
    rows.append(dict(cohort=cohort,seed=seed,router=label,mode=mode,**a))
 d=pd.DataFrame(rows);d.to_csv(R/'factorial_traces.csv',index=False)
 g=d[d.cohort==cohort]
 assert len(g)==600 and g.peak_mem_gib.max()<=16
 print(cohort,g.groupby(['router','mode'])[['post_ot_pct','p95_s','switches']].mean())
 for metric in ['post_ot_pct','p95_s']:
  p=g.pivot(index='seed',columns=['router','mode'],values=metric)
  for ctrl in ['Myopic','H1risk']:
   delta=p['Lookahead']-p[ctrl]
   assert np.allclose(delta.Fixed,0)
   diff=(delta['Quant-CostAware']-delta.Fixed).values
   mean,lo,hi=q.boot_ci(diff)
   effects.append(dict(cohort=cohort,control=ctrl,metric=metric,mean=mean,lo=lo,hi=hi,n=len(diff),positive=(diff>0).sum(),negative=(diff<0).sum()))
pd.DataFrame(effects).to_csv(R/'factorial_effects.csv',index=False)
print(pd.DataFrame(effects).to_string(index=False))
print('DONE FACTORIAL')
