from run_section44_residency import *
import inspect,section44_sim,torch
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
meta=json.loads((OUTDIR/'residency_summary.json').read_text())
pr=SimParams(**meta['locked_params'])
print(pr)
tf,tc,vf,vc=build_pools()
hw=load_hardware_profile()
s=inspect.getsource(simulate_trace)
marker='    post = [o for o in done'
assert s.count(marker)==1
ns=vars(section44_sim).copy()
exec(s.replace(marker,'    capture.extend(done)\n'+marker),ns)
records=[];stats=[];effects=[]
for cohort,seeds in [('paper',TEST_SEEDS),('new',range(300,400))]:
 for seed in seeds:
  tr=generate_drift_trace(seed,tc,vc,T_TOTAL,T_DRIFT,RATE_TEXT_PRE,RATE_IMG_PRE,BURST_START,BURST_END,BURST_MULT,LULL_START,LULL_END,DEADLINE_S)
  for pol in ['fixed','queue_threshold','no_hysteresis','full_cost_aware']:
   ns['capture']=[]
   r=ns['simulate_trace'](tr,tf,hw,'dynaorch',pol,pr,seed,T_TOTAL,T_DRIFT)
   df=pd.DataFrame(ns['capture'])
   assert len(df)==len(tr) and np.isfinite(df.lat_s).all()
   df['quality']=df.true_qual.where(df.dev>=0,0.)
   df['utility']=df.quality-pr.w_L*df.lat_s/DEADLINE_S
   df['strict_deadline_u']=df.on_time_ok-pr.w_L*df.lat_s/DEADLINE_S
   records.append(df.assign(seed=seed,policy=pol,cohort=cohort))
   cost=pr.c_mig*r['switches']
   stats.append(dict(cohort=cohort,seed=seed,policy=pol,n=len(df),post=r['post_ot_pct'],img=r['pre_img_ot_pct'],sw=r['switches'],unavail=r['unavail_s'],ot=100*df.on_time_ok.mean(),dv=100*df.viol.mean(),net=(df.utility.sum()-cost)/len(df),net_deadline=(df.strict_deadline_u.sum()-cost)/len(df),unserved=(df.dev<0).sum()))
 d=pd.DataFrame(stats);d.to_csv(root/'whole_traces.csv',index=False)
 pd.concat(records,ignore_index=True).to_parquet(root/'whole_parents.parquet',index=False)
 g=d[d.cohort==cohort]
 print(cohort,g.groupby('policy').mean(numeric_only=True).round(5).to_string())
 for metric in ['net','net_deadline','ot','dv','post','img','sw','unavail']:
  p=g.pivot(index='seed',columns='policy',values=metric)
  for ref in ['fixed','queue_threshold','no_hysteresis']:
   v=(p.full_cost_aware-p[ref]).to_numpy()
   m,l,h=paired_bootstrap_ci(v)
   effects.append(dict(cohort=cohort,metric=metric,baseline=ref,mean=m,lo=l,hi=h,n=len(v)))
 pd.DataFrame(effects).to_csv(root/'whole_effects.csv',index=False)
print('DONE WHOLE')
