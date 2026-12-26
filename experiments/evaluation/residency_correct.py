from pathlib import Path
import numpy as np,pandas as pd,json
from run_section44_residency import *
root=Path(__file__).resolve().parent
tf,tc,vf,vc=build_pools(); hw=load_hardware_profile()
def traces(seeds,txt,img):
 return {s:generate_drift_trace(s,txt,img,T_TOTAL,T_DRIFT,RATE_TEXT_PRE,RATE_IMG_PRE,BURST_START,BURST_END,BURST_MULT,LULL_START,LULL_END,DEADLINE_S) for s in seeds}
def run(ts,txt,policy,qt,eps):
 p=SimParams(q_thresh=qt,eps_mig=eps)
 rs=[simulate_trace(tr,txt,hw,'dynaorch',policy,p,s,T_TOTAL,T_DRIFT) for s,tr in ts.items()]
 a=agg_runs(rs)
 score=a['post_ot_mean_pct']+.3*a['pre_img_ot_mean_pct']-.15*a['unavail_mean_s']
 return a,score
val=traces(range(100,110),tf,vf); test=traces(range(300,400),tc,vc)
scan=[]
for eps in [0,1,2,3,4,6,8,10]:
 a,score=run(val,tf,'full_cost_aware',2,eps)
 scan.append(dict(eps=eps,score=score,post=a['post_ot_mean_pct'],pre_img=a['pre_img_ot_mean_pct'],switches=a['switches_mean'],unavail=a['unavail_mean_s']))
scan_df=pd.DataFrame(scan).sort_values('score',ascending=False)
best=scan_df.iloc[0].to_dict()
outs=[]
for name,policy,qt,eps in [('locked_original','full_cost_aware',2,2),('fit_best','full_cost_aware',2,float(best['eps'])),('queue_threshold','queue_threshold',2,0),('fixed','fixed',2,0)]:
 a,score=run(test,tc,policy,qt,eps)
 outs.append(dict(name=name,policy=policy,eps=eps,score=score,post=a['post_ot_mean_pct'],pre_img=a['pre_img_ot_mean_pct'],switches=a['switches_mean'],unavail=a['unavail_mean_s'],peak=a['peak_mem_gib']))
scan_df.to_csv(root/'residency_correct_fit.csv',index=False)
pd.DataFrame(outs).to_csv(root/'residency_correct_test.csv',index=False)
(root/'residency_correct_protocol.json').write_text(json.dumps(dict(validation_seeds=list(range(100,110)),test_seeds=list(range(300,400)),selection='full_cost_aware max post + .3 pre-image - .15 unavailability',best=best),indent=2))
print('FIT SCAN\n',scan_df.to_string(index=False));print('LOCKED TEST\n',pd.DataFrame(outs).to_string(index=False));print('DONE CORRECT RESIDENCY')
