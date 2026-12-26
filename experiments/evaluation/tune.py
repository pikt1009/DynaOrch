from e2 import *
from run_text_dynaorch_s32 import compute_fit_calibration,_fit_grpo_direct,evaluate_s32,score_candidates_s32
from online_lp_adapted import fit_quality,OnlineLP
from paper_controls import queue_aware
from matched_text import run_replay
from wmsched_llm.multinode.session import MultiNodeSession
from wmsched_llm.multinode.routing import policy_features
from wmsched_llm.world_model.features import RunningNormalizer
from wmsched_llm.multinode.predictor import FrozenNodePredictor
indices=sorted({i for n in fit['nodes'] for i in n['instances']})
node=[a['node_index'] for a in fit['actions'][:4]]
reg=[a['registry_index'] for a in fit['actions'][:4]]
rg=fit_quality(fit,indices)
ana=queue_aware(rg,indices)
norm=RunningNormalizer(len(fit['state_names']))
components=torch.load("artifacts/multinode/dispatch_grpo_init_20261028/fit_components.pt",weights_only=True,map_location="cpu")
for k in ['mean','std']:setattr(norm,k,components['normalizer'][k])

import multiprocessing,itertools
from wmsched_llm.routing.grpo import GRPORouter
state=torch.load(R/'actor.pt',weights_only=True)
actor=GRPORouter(57,5,hidden_dim=32,clip_ratio=.2,kl_coef=.01)
actor.load_state_dict(state['actor'])
actor.eval().requires_grad_(False)
def evalone(d,cfg):
 df=evaluate_s32(d,base,norm,state['cal'],node,reg,cfg,actor=actor,K=3,seed=2026)[0]
 a=metrics(df).mean(0)
 l=np.sort(df.latency_s.values)
 return df,dict(OT=a[0],mean_utility=a[1],DV=a[2],P95=l[int(np.ceil(.95*len(l)))-1],CVaR=l[-int(np.ceil(.05*len(l))):].mean())
def measure(p):
 params=dict(zip(('future_w','s_rssm_w','temp_ot'),p))
 return dict(**params,**evalone(fit,dict(cf,**params))[1])
if __name__=='__main__':
 # Exploratory, same trained shortlist. Prioritize OT with no increase in FIT DV and small upper-tail tolerance.
 grid=list(itertools.product([.2,.35,.5],[.15,.5],[.75,1.5,2.25]))
 with multiprocessing.get_context('fork').Pool(6) as pool: df=pd.DataFrame(pool.map(measure,grid,chunksize=1))
 df.to_csv(R/'exploratory_fit_grid.csv',index=False)
 ref0=df.query('future_w==0.35 and s_rssm_w==0.15 and temp_ot==1.5').iloc[0]
 elig=df[(df.DV<=ref0.DV)&(df.P95<=ref0.P95+.15)&(df.CVaR<=ref0.CVaR+.30)]
 opt=elig.sort_values(['OT','mean_utility','CVaR'],ascending=[False,False,True]).iloc[0]
 print('BASELINE FIT',ref0.to_dict());print('SELECTED FIT',opt.to_dict())
 pars=dict(cf,**{k:float(opt[k]) for k in ('future_w','s_rssm_w','temp_ot')})
 (R/'exploratory_config.json').write_text(json.dumps(pars,indent=2))
 if pars!=cf:
  v,stats=evalone(vdata,pars)
  print('VALIDATION',stats)
  compare(v,{n:pd.read_parquet(R/('validation_'+n+'.parquet')) for n in ['Dyna','Analytic','OnlineLP']},'exploratory')
 print('DONE GRID')
