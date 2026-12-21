import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_completed(path):
    records = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['model'], row['dataset'], row['request_id']
            if key in records:
                raise ValueError(f'Duplicate sample group {key}')
            records[key] = row
    return records


@torch.inference_mode()
def sample(model, tokenizer, prompt, seed, sample_count):
    tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors='pt').to('cuda')
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    ids = model.generate(**tokens, max_new_tokens=512, do_sample=True, temperature=.7,
        top_p=1., top_k=0, num_return_sequences=sample_count, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    output = ids[:, tokens['input_ids'].shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    lengths = [next((j+1 for j, token in enumerate(row) if token in eos_ids), len(row)) for row in output]
    responses = tokenizer.batch_decode(output, skip_special_tokens=True)
    if len(responses) != sample_count or not all(length > 0 for length in lengths):
        raise RuntimeError('Unexpected completion count or token length')
    return elapsed, lengths, responses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--batch-n', type=int, default=3, choices=(2,3))
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    records = json.loads((args.folder/'best_route_inputs.json').read_text())
    if args.smoke:
        records = [next(row for row in records if row['split']=='fit' and row['dataset']==task)
                   for task in ('gsm8k','mbpp')]
    output = args.folder / ('best_route_smoke.jsonl' if args.smoke else 'best_route_samples.jsonl')
    completed = read_completed(output)
    models = ('Qwen3-0.6B','Qwen3-1.7B','Qwen3-4B','Qwen3-8B')
    for name in models:
        pending = [r for r in records if (name,r['dataset'],r['request_id']) not in completed]
        if not pending:
            continue
        path = Path('runs/models')/('Qwen--'+name)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
            torch_dtype=torch.bfloat16, device_map={'':'cuda'}).eval()
        warmup = tokenizer('Ready', return_tensors='pt').to('cuda')
        with torch.inference_mode():
            model.generate(**warmup, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for i,row in enumerate(pending):
            key = row['dataset'] + ':' + row['request_id'] + ':' + name
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
            seconds, lengths, responses = sample(model, tokenizer, row['prompt'], seed, args.batch_n)
            record = dict(model=name, dataset=row['dataset'], request_id=row['request_id'], split=row['split'],
                          seed=seed, generated_tokens=lengths, responses=responses, generation_s=seconds)
            with output.open('a',encoding='utf-8') as file:
                print(json.dumps(record,ensure_ascii=False),file=file)
            if args.smoke or (i+1)%20==0:
                print(name,i+1,len(pending),row['dataset'],round(seconds,3),lengths,flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(read_completed(output)) == len(models)*len(records)
    print('COMPLETE',len(models),len(records),args.batch_n,flush=True)


if __name__=='__main__':
    main()

