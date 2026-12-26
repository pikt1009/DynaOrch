from pathlib import Path
import run_spe_real_s2_quant_swap as q, pandas as pd, numpy as np, json, torch
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
meta=json.loads((q.OUTDIR/'real_s2_quant_swap_d20.json').read_text())
q.DEADLINE_S=meta['deadline_s']
q.RATE_TEXT_POST=meta['rate_text_post']
tf,tc,vf,vc,hw=q.build_quant_pools()
# Controlled ablation: same per-request estimates, same drift logic; original analytic myopic scoring, no lookahead
for x in tf+tc:
 for column in ['est_svc','est_qual']:
  x[column+'_ana']=x[column+'_dyna'].copy()
prev=pd.read_csv(root/'e3_traces.csv')
rows=[]
for cohort,seeds in [('original',range(20)),('replication',range(200,300))]:
 for s in seeds:
  trace=q.gen_trace(s,tc,vc)
  b=q.sim_quant_trace(trace,tf,hw,'Analytic','Quant-CostAware',s,eps_mig=meta['best_eps_mig'])
  v=prev[(prev.seed==s)&(prev['mode']=='Quant-CostAware')&(prev.router=='DynaOrch')].iloc[0]
  rows.append(dict(cohort=cohort,seed=s,myopic_ot=b['post_ot_pct'],myopic_p95=b['p95_s'],ot_diff=v.post_ot_pct-b['post_ot_pct'],p95_diff=v.p95_s-b['p95_s'],switches=b['switches']))
df=pd.DataFrame(rows);df.to_csv(root/'e3_control_traces.csv',index=False)
summary=[]
for cohort,sub in df.groupby('cohort'):
 for col in ['ot_diff','p95_diff']:
  mean,lo,hi=q.boot_ci(sub[col].values)
  summary.append(dict(cohort=cohort,metric=col,n=len(sub),mean=mean,lo=lo,hi=hi))
print(pd.DataFrame(summary).to_string(index=False))
pd.DataFrame(summary).to_csv(root/'e3_control_effects.csv',index=False)
print('DONE CONTROL')
