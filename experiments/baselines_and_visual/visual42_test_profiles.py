"""Collect held-out visual service outcomes from the original BF16 backend."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from visual42_gpu_backend import load_backend


ROOT = Path('/root/autodl-tmp/wmsched_formal_inputs_parent_T5LpjQ/inputs')
MODELS = {
    '2b': '/root/wmsched_rsvqa_stage2_models_20261106/Qwen3-VL-2B-Instruct',
    '4b': '/root/wmsched_rsvqa_4b_model_20261108/Qwen3-VL-4B-Instruct',
}


def requests():
    parents = json.loads((ROOT / 'requests.json').read_text())
    rows = [dict(row, question=row['prompt']) for row in parents
            if row['split'] == 'test' and row['request_id'].startswith('rsvqa_lr_test_')]
    fit = json.loads(Path('visual_profile_pairs.json').read_text())
    assert len(rows) == 80 and len({row['request_id'] for row in rows}) == len(rows)
    test_images = {row['image_sha256'] for row in rows}
    for split in ('train', 'validation_queue'):
        assert test_images.isdisjoint(row['image_sha256'] for row in fit[split])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    rows = requests()
    if args.check_inputs:
        print('Independent test questions', len(rows))
        return
    path = Path('visual42_test_profiles.jsonl')
    completed = set()
    if path.exists():
        completed = {(row['model_key'], row['request_id']) for line in path.read_text().splitlines()
                     if (row := json.loads(line))}
    for key, model in MODELS.items():
        pending = [row for row in rows if (key, row['request_id']) not in completed]
        if not pending:
            continue
        generate, profile = load_backend(model, ROOT)
        generate(rows[0])
        Path(f'visual42_test_{key}_load.json').write_text(json.dumps(profile))
        for index, row in enumerate(pending):
            started = time.perf_counter()
            outcome = generate(row)
            outcome.update(request_id=row['request_id'], model_key=key, request_s=time.perf_counter() - started)
            with path.open('a', encoding='utf-8') as handle:
                print(json.dumps(outcome), file=handle)
            if index % 10 == 0:
                print(key, index + 1, len(pending), flush=True)
        del generate
        gc.collect()
        torch.cuda.empty_cache()
    assert len(path.read_text().splitlines()) == len(rows) * len(MODELS)
    print('Independent test profiles complete', len(rows)*len(MODELS))


if __name__ == '__main__':
    main()
