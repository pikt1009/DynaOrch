import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import torch

from matched_text import analytic, gather, run_replay, summary, target
from wmsched_llm.evaluation.task_evaluators import evaluate_gsm8k
from wmsched_llm.multinode.full_dispatch_experiment import load


MODEL_NAMES = ('Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-4B', 'Qwen3-8B')


def json_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def gsm_answers():
    return {row['id']: row['answer']
            for path in sorted(Path('data/processed/gsm8k').glob('*.jsonl'))
            for row in json_rows(path)}


def score_rows(rows, mbpp_scores):
    answers = gsm_answers()
    scores = {}
    for row in rows:
        key = row['model'], row['dataset'], row['request_id']
        if row['dataset'] == 'gsm8k':
            labels = [bool(evaluate_gsm8k(response, answers[row['request_id']]))
                      for response in row['responses']]
        else:
            labels = mbpp_scores.get((row['model'], row['request_id']))
            if labels is None:
                raise ValueError('Missing isolated MBPP result for ' + repr(key))
        if len(labels) != len(row['responses']) or len(labels) != 3:
            raise ValueError('Expected three scores for ' + repr(key))
        scores[key] = np.asarray(labels, dtype=bool)
    return scores


def profile_costs(dataset, fit_keys, indices):
    costs = {}
    for ep in dataset['episodes']['train']:
        for t, key in enumerate(zip(ep['datasets'], ep['request_ids'])):
            if key in fit_keys:
                costs[key] = ep['inference_s'][t, indices].numpy()
    return costs


class BestRoute:
    def __init__(self, folder, fit, check):
        records = json_rows(folder/'best_route_samples.jsonl')
        keys = json.loads((folder/'best_route_request_ids.json').read_text())
        fit_keys = set(map(tuple,keys['fit']))
        check_keys = set(map(tuple,keys['check']))
        assert fit_keys == set(gather(fit)) and check_keys == set(gather(check))
        assert not fit_keys & check_keys
        self.samples = {(r['model'],r['dataset'],r['request_id']):r for r in records}
        assert len(records) == len(self.samples) == 4 * (len(fit_keys) + len(check_keys))
        assert set(self.samples) == {(name,*key) for name in MODEL_NAMES for key in fit_keys | check_keys}
        mbpp = json_rows(folder/'best_route_mbpp_scores.jsonl')
        mbpp_scores = {(r['model'],r['request_id']):r['scores'] for r in mbpp}
        assert len(mbpp_scores)==len(mbpp)
        self.labels = score_rows(records,mbpp_scores)
        self.prompts = {(r['dataset'],r['request_id']):r['prompt']
                        for r in json.loads((folder/'best_route_inputs.json').read_text())}
        canonical = {self.prompts[key].strip() for key in check_keys}
        train, calibration = [], []
        for dataset in ('gsm8k','mbpp'):
            eligible = sorted(key for key in fit_keys if key[0]==dataset and self.prompts[key].strip() not in canonical)
            for i,key in enumerate(eligible):
                (calibration if i % 5 == 0 else train).append(key)

        names = fit['catalog']['registry']
        self.indices = sorted({idx for node in fit['nodes'] for idx in node['instances']})
        assert [next(name for name in MODEL_NAMES if name in names[idx])
                for idx in self.indices] == list(MODEL_NAMES)
        self.models_by_index = dict(zip(self.indices,MODEL_NAMES))
        self.vectorizer = HashingVectorizer(n_features=1024,ngram_range=(1,2),alternate_sign=False)
        profiles=profile_costs(fit,set(train),self.indices)
        self.cost = {task: np.column_stack([
            np.mean([profiles[key] for key in train if key[0]==task],axis=0),
            [np.mean([self.samples[name,*key]['generation_s'] for key in train if key[0]==task]) for name in MODEL_NAMES],
        ]) for task in ('gsm8k','mbpp')}

        ranking_text, ranking_label = [], []
        for name in MODEL_NAMES:
            for key in train:
                for text,label in zip(self.rank_text(name,key),self.labels[name,*key]):
                    ranking_text.append(text)
                    ranking_label.append(label)
        self.proxy = LogisticRegression(C=1.0,max_iter=150,random_state=2026)
        self.proxy.fit(self.vectorizer.transform(ranking_text),ranking_label)
        request_features = self.vectorizer.transform([self.prompts[key] for key in train])
        quality_fit = gather(fit)
        train_y = np.asarray([self.matches(quality_fit,key) for key in train],dtype=int)
        self.router = MLPClassifier(hidden_layer_sizes=(64,),max_iter=200,random_state=2026,
                                   early_stopping=False)
        self.router.fit(request_features,train_y)
        probabilities = self.router.predict_proba(
            self.vectorizer.transform([self.prompts[key] for key in calibration]))
        if probabilities.shape != (len(calibration),8):
            raise RuntimeError('Model-and-sample-count head dimension differs')
        gold = np.asarray([self.matches(quality_fit,key) for key in calibration]).reshape(-1,8)
        scores = []
        for threshold in (.4,.5,.6,.7,.8,.9):
            matches, costs = [], []
            for key,p,y in zip(calibration,probabilities,gold):
                costs_by_action = self.cost[key[0]].reshape(-1)
                acceptable = np.flatnonzero(p>=threshold)
                chosen = min(acceptable,key=lambda i: costs_by_action[i]) if len(acceptable) else 6
                matches.append(y[chosen])
                costs.append(costs_by_action[chosen])
            scores.append((np.mean(matches),-np.mean(costs),threshold))
        self.threshold = max(scores)[2]
        self.validation_matches = max(scores)[0]
        self.fit_size, self.validation_size = len(train),len(calibration)
        self.check_keys = check_keys
        self.actions_used = []

    def rank_text(self,name,key):
        text = self.prompts[key]
        return [f'{key[0]} {name} {text} RESPONSE {r}' for r in self.samples[name,*key]['responses']]

    def rank(self,name,key):
        features = self.vectorizer.transform(self.rank_text(name,key))
        return int(self.proxy.predict_proba(features)[:,1].argmax())

    def matches(self,quality,key):
        route = []
        reference = bool(quality[key][self.indices[-1]])
        for index,name in zip(self.indices,MODEL_NAMES):
            route.append(bool(quality[key][index])>=reference)
            route.append(bool(self.labels[name,*key][self.rank(name,key)])>=reference)
        return route

    def __call__(self,session,actions,key):
        candidates = {a:target(session,a)[1] for a in actions}
        probability = self.router.predict_proba(self.vectorizer.transform([self.prompts[key]])).reshape(4,2)
        cost = self.cost[key[0]]
        valid = [(a,j,n) for a,index in candidates.items() for j in [self.indices.index(index)]
                 for n in range(2) if probability[j,n]>=self.threshold]
        if valid:
            a,j,n = min(valid,key=lambda r:(cost[r[1],r[2]],r[2],r[0]))
        else:
            strongest = max(candidates.values())
            a = analytic(session,[a for a,index in candidates.items() if index==strongest],key)
            j,n = self.indices.index(strongest),0
        if n:
            index = self.indices[j]
            row_num = session.env.cursor
            name = MODEL_NAMES[j]
            started = time.perf_counter()
            selection = self.rank(name,key)
            scorer_seconds = time.perf_counter()-started
            profile = self.samples[name,*key]
            session.env.episode['inference_s'][row_num,index] = profile['generation_s']+scorer_seconds
            session.env.episode['quality'][row_num,index] = float(self.labels[name,*key][selection])
        self.actions_used.append((MODEL_NAMES[j],(1,3)[n]))
        return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--smoke-gsm8k',action='store_true')
    args = parser.parse_args()
    if args.smoke_gsm8k:
        rows = [r for r in json_rows(args.folder/'best_route_smoke.jsonl') if r['dataset']=='gsm8k']
        results=score_rows(rows,{})
        assert len(results)==4
        print('GSM8K smoke scoring groups',len(results),'labels',sum(len(row) for row in results.values()))
        return
    torch.set_num_threads(2)
    _,fit,check,_,_=load('.','artifacts/multinode/full_dispatch_inputs_20261028.pt','cpu')
    best = BestRoute(args.folder,fit,check)
    episodes = [dict(ep, inference_s=ep['inference_s'].clone(), quality=ep['quality'].clone())
                for ep in check['episodes']['train']]
    data=dict(check,episodes=dict(train=episodes))
    rows = run_replay(data,best)
    reference=pd.read_parquet(args.folder/'frozen_internal/policy.parquet')
    report = summary(rows,reference)
    report.update(threshold=best.threshold, fit_identities=best.fit_size, validation_identities=best.validation_size,
                  validation_match_rate=float(best.validation_matches),
                  three_sample_actions=sum(n==3 for _,n in best.actions_used),
                  scope='two_node_best_route_adaptation')
    rows.to_parquet(args.folder/'best_route_adapted.parquet',index=False)
    (args.folder/'best_route_metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()

