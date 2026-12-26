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

from wmsched_llm.routing.grpo import GRPORouter
from scipy.special import expit
import copy,inspect,math,multiprocessing
# Use the archived scorer unchanged except to retain computed per-action CVaR.
src=inspect.getsource(score_candidates_s32)
assert src.count("scores[a] = float(")==1
scope=dict(vars(__import__('run_text_dynaorch_s32')))
exec(src.replace('scores[a] = float(', 'tails[a]=float(cvar95); scores[a] = float('),scope)
score=scope['score_candidates_s32']
opts={k:cf[k] for k in ('H','w_L','q_bonus','eta','delta_dl','future_w','s_rssm_w','temp_ot','l_tail_mult','res_scale')}
state=torch.load(R/'actor.pt',weights_only=True)
actor=GRPORouter(57,5,hidden_dim=32,clip_ratio=.2,kl_coef=.01)
actor.load_state_dict(state['actor'])
actor.eval().requires_grad_(False)
pbase={'RSSM':base}
for tag,kind in [('MLP','mlp_capacity'),('Reset','rssm_reset')]:
 path=W/'runs/routing/matched_predictors_cuda_20261024_203201_15968/predictors'/kind/'best.pt'
 pbase[tag]=FrozenNodePredictor(base.data,bundle['dataset_sha256'],path)
def calib_fn(name):
 return compute_fit_calibration(fit,pbase[name],indices,node,reg)
def branch(s,a):
 b=copy.copy(s); env=b.env=copy.copy(s.env)
 env.records=list(env.records);env.jobs=[list(j) for j in env.jobs]
 env.ready=list(env.ready)
 ls=[];qs=[]
 for step in range(cf['H']):
  if env.done: break
  if step:
   b.begin_decision(enable_probe=False)
   ids=b.mask().nonzero().flatten().tolist()
   opt=ana(b,ids,(env.episode['datasets'][env.cursor],env.episode['request_ids'][env.cursor])) if ids[0]<4 else 4
  else: opt=a
  rr=b.step(opt);ls.append(rr['latency_s']);qs.append(rr['quality'])
 l=np.array(ls);q=np.array(qs)
 return dict(nfuture=len(l)-1,latency=l[0],correct=q[0],U0=q[0]-.03*l[0]/15,U4=np.mean(q-.03*l/15),OT4=np.mean(q*(l<=15)))
def audit(task):
 tag,epi=task;d=check if tag=='original' else vdata
 ep=d['episodes']['train'][epi]
 s=MultiNodeSession(ep,d['catalog'],d['nodes'],d['config'])
 preds={k:p.fork() for k,p in pbase.items()}
 bias={k:cal[k]['rssm_b0'].clone() for k in preds}
 pending=[];lam=cf['lam0'];gen=torch.Generator().manual_seed(2026+epi)
 output=[]
 while not s.env.done:
  t=s.env.cursor;now=float(ep['arrivals'][t]);viol=[];keep=[]
  for fin,act,raw,lat in pending:
   if fin<=now:
    for k in preds:bias[k][act]=cf['beta_b']*bias[k][act]+(1-cf['beta_b'])*(lat-raw[k])
    viol.append(lat>15)
   else:keep.append((fin,act,raw,lat))
  pending=keep
  if viol:lam=max(0.,min(2.,lam+cf['eta_lam']*(np.mean(viol)-cf['delta_dl'])))
  s.begin_decision(enable_probe=False)
  mask=s.mask()
  legal=mask[:4].nonzero().flatten().tolist()
  assert len(legal)>=2 and float(ep['context'][t,9])==15
  fs={k:p.predict(s) for k,p in preds.items()}
  cand=legal
  if len(legal)>3:
   feat=policy_features(s.state(),fs['RSSM'],norm,method='rssm').reshape(1,-1)
   top,_=actor.select_top_k(feat,mask.float()[None],k=3)
   cand=top[0].tolist()
  ds=ep['datasets'][t]
  mean,scale,weights,offset=rg[ds]
  qa=expit(np.r_[1,(ep['context'][t,7:9].numpy()-mean)/scale]@weights+offset)
  est=s.env.estimates()
  fs['Analytic']=dict(quality_prob=torch.tensor([qa[indices.index(r)] for r in reg],dtype=torch.float32),latency_s=torch.tensor([est.get((n,r),.05) for n,r in zip(node,reg)],dtype=torch.float32))
  rngstate=gen.get_state();scores={};tails={}
  for k in fs:
   param=dict(opts,N=32)
   if k=='Analytic':param.update(s_rssm_w=0.)
   gen.set_state(rngstate)
   scope['tails']={}
   scores[k],_=score(s,fs[k],legal,15.,bias.get(k,torch.zeros(4)),lam,cal.get(k,cal['RSSM']),node,reg,gen,**param)
   if k=='RSSM':tails[32]=scope['tails']
  chosen=cand[int(scores['RSSM'][cand].argmax())]
  if tag=='original':
   for nn in [8,16,64,256]:
    gn=torch.Generator().set_state(rngstate)
    scope['tails']={}
    scores['RSSM'+str(nn)],_=score(s,fs['RSSM'],legal,15.,bias['RSSM'],lam,cal['RSSM'],node,reg,gn,N=nn,**opts)
    tails[nn]=scope['tails']
  # No measured outcomes accessed for the branch until scores are locked.
  for a in legal:
   m=branch(s,a)
   output.append(dict(sample=tag,episode=epi,step=t,task=ds,aid=a,short=a in cand,chosen=a==chosen,rho=float(ep['offered_load']),**m,**{k:float(sc[a]) for k,sc in scores.items()},**{'tail'+str(n):v[a] for n,v in tails.items()}))
  row=s.step(chosen)
  for k,p in preds.items():p.commit(chosen,s.feedback())
  pending.append((float(row['finish_s']),chosen,{k:float(fs[k]['latency_s'][chosen].clamp_min(.05)) for k in preds},float(row['latency_s'])))
 return output
if __name__=='__main__':
 ctx=multiprocessing.get_context('fork')
 with ctx.Pool(2) as pool:
  cal=dict(zip(['MLP','Reset'],pool.map(calib_fn,['MLP','Reset'])))
 cal['RSSM']=state['cal']
 print('ready')
 for tag,data in [('original',check),('validation',vdata)]:
  with ctx.Pool(6) as pool:
   batches=pool.map(audit,[(tag,i) for i in range(len(data['episodes']['train']))],chunksize=1)
  z=pd.DataFrame([r for part in batches for r in part])
  z.to_csv(R/('e1_'+tag+'_branches.csv'),index=False)
  df=ref if tag=='original' else pd.read_parquet(R/'validation_Dyna.parquet')
  chosen=z[z.chosen]
  assert np.array_equal(chosen.aid,df.joint_action) and np.allclose(chosen.latency,df.latency_s) and np.array_equal(chosen.correct,df.quality)
  print('verified factual replay',tag,len(df),len(z))
 print('DONE E1')
