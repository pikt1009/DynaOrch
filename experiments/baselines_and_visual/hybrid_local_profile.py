import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import random
import re
import sys
import time
from threading import Lock
from types import SimpleNamespace
from xml.etree import ElementTree

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


MODELS = {'planner':'Qwen3-1.7B','edge':'Qwen3-0.6B','cloud':'Qwen3-8B'}


def published_planner_prompt(source):
    tree = ast.parse(source.read_text(encoding='utf-8'))
    entry = next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run_parallel_execution')
    candidates = [x.value.value for x in ast.walk(entry)
        if isinstance(x,ast.Assign) and isinstance(x.value,ast.Constant) and isinstance(x.value.value,str)
        and any(isinstance(t,ast.Name) and t.id=='system_prompt' for t in x.targets)]
    prompt = next(p for p in candidates if 'Executor Model Profiles' in p)
    return prompt.replace('Llama 3.2 3B','Qwen3-0.6B').replace('GPT-4o','Qwen3-8B')


def parse_plan(value):
    match = re.search(r'<Plan>.*?</Plan>',value,re.S)
    if not match:
        raise ValueError('Planner did not finish an XML plan')
    markup = re.sub(r'&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[\da-fA-F]+;)','&amp;',match.group())
    steps={}
    for node in ElementTree.fromstring(markup):
        if node.tag != 'Step':
            raise ValueError('Unexpected plan element')
        row = {key:node.attrib.get(key,'') for key in ('ID','Task','Difficulty','Token','Rely')}
        step = int(row['ID'])
        depends = tuple(int(key.strip()) for key in row['Rely'].split(',') if key.strip())
        if step != len(steps)+1 or any(key not in steps for key in depends) or not row['Task']:
            raise ValueError('Malformed DAG dependency')
        cap = min(256,max(24,int(row['Token'] or '128')))
        if step>1 and not depends:
            depends = (1,)
        steps[step] = dict(row, parents=depends, cap=cap, Rely=','.join(map(str,depends)))
    if len(steps) < 2 or len(steps)>6:
        raise ValueError('Expected two to six plan steps')
    last = max(steps)
    steps[last]['parents'] = tuple(range(1,last))
    steps[last]['Rely'] = ','.join(map(str,range(1,last)))
    return steps


class Inference:
    def __init__(self, models_dir, device):
        self.models, self.tokenizers = {}, {}
        self.device = device
        self.node_lock = defaultdict(Lock)
        for name in MODELS.values():
            path = models_dir / ('Qwen--' + name)
            self.tokenizers[name]=AutoTokenizer.from_pretrained(path,local_files_only=True)
            self.models[name]=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
                torch_dtype=torch.bfloat16,device_map={'':device}).eval()

    @torch.inference_mode()
    def generate(self, role, messages, cap, sample=False):
        name = MODELS[role]
        tok, net = self.tokenizers[name],self.models[name]
        prep_start = time.perf_counter()
        model_input = tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_dict=True,return_tensors='pt').to(self.device)
        prepared_s = time.perf_counter() - prep_start
        options = dict(temperature=.5,top_p=.9,top_k=0) if sample else dict(temperature=None,top_p=None,top_k=None)
        with self.node_lock[int(role=='cloud')]:
            if self.device=='cuda':
                torch.cuda.synchronize()
            start=time.perf_counter()
            output=net.generate(**model_input,max_new_tokens=cap,do_sample=sample,
                pad_token_id=tok.pad_token_id,**options)
            if self.device=='cuda':
                torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
        width=model_input['input_ids'].shape[1]
        produced=output[0,width:]
        return tok.decode(produced,skip_special_tokens=True), dict(role=role,model=name,
                  generation_s=elapsed,prepare_s=prepared_s,input_tokens=int(width),output_tokens=int(produced.shape[0]))


class Embedder:
    def __init__(self, path):
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
        self.net=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32).eval()
        self.embeddings=self

    @torch.inference_mode()
    def create(self, *, model, input):
        tokens = self.tok([input],max_length=1024,truncation=True,return_tensors='pt')
        out = self.net(**tokens).last_hidden_state[:,-1,:]
        vector=F.normalize(out,p=2,dim=1)[0].tolist()
        return SimpleNamespace(data=[SimpleNamespace(embedding=vector)])


def run_parent(example,inference,folder,upstream):
    import router
    from execution import build_step_prompt
    logger=logging.getLogger('section42-hybrid')
    query=example['prompt']
    started=time.perf_counter()
    planner_prompt=published_planner_prompt(upstream/'execution.py')
    plan, planner=inference.generate('planner',
        [{'role':'system','content':planner_prompt},{'role':'user','content':query}],600)
    try:
        steps=parse_plan(plan)
    except (ValueError, ElementTree.ParseError) as exc:
        return dict(request_id=example['request_id'],status='planner_failed',note=str(exc),
                    elapsed_s=time.perf_counter()-started,planner=planner)
    config=dict(ckpt_path=str(upstream/'router_trained_vllm.pt'),token_budget_max=2048.,
                latency_budget_max=15.,delta0=0.,alpha_B=.5,alpha_L=.5,tau=.1)
    outputs, logs = {}, {}
    used = planner['output_tokens']
    with ThreadPoolExecutor(max_workers=2) as workers:
        while len(outputs)<len(steps):
            ready=[i for i,step in steps.items() if i not in outputs
                   and set(step['parents']).issubset(outputs)]
            if not ready:
                raise RuntimeError('No ready step in DAG')
            state={str(i):dict(step,Result=outputs.get(i)) for i,step in steps.items()}
            jobs={}
            for i in ready:
                if used>=2048-128:
                    break
                decision_start=time.perf_counter()
                until=decision_start-started
                cloud, route=router.pre_evaluate_step(query,steps[i],used,until,list(steps.values()),config,logger)
                if 'error' in route:
                    raise RuntimeError('HybridFlow router: '+route['error'])
                cloud = cloud and not example.get('private_request', False)
                prompt, _, system = build_step_prompt(str(i),state,query)
                system=system.replace('a multiple-choice problem','a mathematical reasoning problem')
                cap=min(steps[i]['cap'],2048-used-128)
                used+=cap
                record=dict(id=i,parents=steps[i]['parents'],decision_s=time.perf_counter()-decision_start,cap=cap)
                jobs[i]=(workers.submit(inference.generate,'cloud' if cloud else 'edge',
                              [{'role':'system','content':system},{'role':'user','content':prompt}],cap,True),record)
            if not jobs:
                return dict(request_id=example['request_id'],status='budget_exhausted',
                            elapsed_s=time.perf_counter()-started,planner=planner,steps=list(logs.values()))
            for i,(job,record) in jobs.items():
                outputs[i],service=job.result()
                used+=service['output_tokens']-record['cap']
                logs[i]=dict(record,**service)
    context='\n'.join(f'Step {i}: {outputs[i]}' for i in sorted(outputs))
    answer,summary=inference.generate('edge',[{'role':'user','content':
        f'{query}\n\nSubtask results:\n{context}\nGive the final numeric answer.'}],128)
    return dict(request_id=example['request_id'],status='completed',response=answer,
                elapsed_s=time.perf_counter()-started,planner=planner,steps=list(logs.values()),summary=summary)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    folder=args.folder
    upstream=folder/'hybrid-src/planner'
    sys.path[:0]=[str(folder/'hybrid-deps'),str(upstream)]
    import router
    from router_train import RouterConfig, RouterNet
    router.ROUTER_MODEL=RouterNet(RouterConfig())
    router.ROUTER_MODEL.load_state_dict(torch.load(upstream/'router_trained_vllm.pt',weights_only=True,map_location='cpu'))
    router.ROUTER_MODEL.eval()
    router.ROUTER_CLIENT=Embedder(folder/'hybrid-embed-mirror')
    data=json.loads((folder/'best_route_inputs.json').read_text())
    rows=[r for r in data if r['split']==('fit' if args.smoke else 'check') and r['dataset']=='gsm8k']
    if args.smoke:
        rows=rows[:1]
    output=folder/('hybrid_cpu_smoke.jsonl' if args.smoke else 'hybrid_parent_profiles.jsonl')
    completed={json.loads(line)['request_id'] for line in output.read_text().splitlines()} if output.exists() else set()
    pending=[r for r in rows if r['request_id'] not in completed]
    if not pending:
        print('HybridFlow checkpoint complete',len(rows),flush=True)
        return
    locked = set(json.loads((folder/'hybrid_private_ids.json').read_text()))
    inference=Inference(Path('runs/models'),args.device)
    for row in pending:
        random.seed(row['request_id'])
        torch.manual_seed(2026)
        result=run_parent(dict(row, private_request=row['request_id'] in locked),inference,folder,upstream)
        with output.open('a',encoding='utf-8') as handle:
            print(json.dumps(result),file=handle)
        print(result['request_id'],result['status'],round(result['elapsed_s'],3),flush=True)


if __name__=='__main__':
    main()

