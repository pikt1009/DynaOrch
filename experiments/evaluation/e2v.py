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
cal=compute_fit_calibration(fit,base,indices,node,reg)
print('cal',cal['rssm_b0'])
actor=_fit_grpo_direct(fit,base,norm,cal,node,reg,cf)
print('proposer ready')
torch.save({'actor':actor.state_dict(),'cal':cal},R/'actor.pt')
def evaluate(d):
 return evaluate_s32(d,base,norm,cal,node,reg,cf,actor=actor,K=3,seed=2026)[0]
x=evaluate(check)
print('replication',metrics(x).mean(0),'flips',int((x.joint_action!=ref.joint_action).sum()))
assert (x.joint_action==ref.joint_action).all() and np.allclose(x.latency_s,ref.latency_s)
y=evaluate(vdata)
bb={'Analytic':run_replay(vdata,ana),'OnlineLP':run_replay(vdata,OnlineLP(indices,rg))}
for name,d in dict(Dyna=y,**bb).items():
 d.to_parquet(R/('validation_'+name+'.parquet'),index=False)
 print(name,metrics(d).mean(0),np.percentile(d.latency_s,95))
compare(y,bb,'validation')
print('DONE E2V')
