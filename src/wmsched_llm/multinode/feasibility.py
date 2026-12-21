"""CPU-only quality-capacity certificate, never an executable oracle router."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from .service_quality import QualityConstraint, fit_quality_reference, same_stream_quality_reference
from .session import MultiNodeSession
from .train import validate_dataset
from ..world_model.replay import sha256


def quality_feasibility(data, reference=None, *, evaluation_reference=None):
    reference = fit_quality_reference(data) if reference is None else reference
    QualityConstraint(reference)
    evaluation_reference = reference if evaluation_reference is None else evaluation_reference
    QualityConstraint(evaluation_reference)
    if set(reference['targets']) != set(evaluation_reference['targets']):
        raise ValueError('Training and evaluation references must cover the same tasks')
    phases = {}
    for phase in ('train', 'validation'):
        counts, correct, refused = Counter(), Counter(), Counter()
        identities = {task: set() for task in reference['targets']}
        for ep in data['episodes'][phase]:
            session = MultiNodeSession(ep, data['catalog'], data['nodes'], data['config'])
            while not session.env.done:
                t = session.env.cursor
                task = ep['datasets'][t]
                if task not in identities:
                    raise ValueError('Quality audit encountered a task without a fixed quality reference')
                allowed = session.mask()
                values = torch.tensor([0. if a['kind'] == 'reject' else
                    float(ep['quality'][t, a['registry_index']] >= 1-1e-9) for a in session.actions])
                # Current outcomes may be read ONLY in this capacity certificate.
                action = int(values.masked_fill(~allowed, -torch.inf).argmax())
                row = session.step(action)
                counts[task] += 1
                correct[task] += int(row['quality'])
                refused[task] += int(row['rejected'])
                identities[task].add(ep['request_ids'][t])
        phases[phase] = {}
        targets = reference if phase == 'train' else evaluation_reference
        for task, target in targets['targets'].items():
            n = counts[task]
            required = math.ceil((target-1e-12)*n) if n else 0
            impossible = correct[task] < required
            phases[phase][task] = dict(samples=n, unique_requests=len(identities[task]),
                oracle_correct=correct[task], required_correct=required, target=target,
                correct_request_deficit=max(required-correct[task], 0),
                quality_only_upper_bound=correct[task]/n if n else None,
                no_legal_dispatch=refused[task], impossible=impossible,
                status='missing_task' if not n else 'impossible' if impossible else 'not_ruled_out')
    return dict(protocol='authorized_resident_quality_capacity_certificate_v1', reference=reference,
        validation_reference=evaluation_reference,
        **phases, oracle_is_executable_policy=False, latency_constraints_ignored=True,
        catalog_candidates=len(data['catalog']['registry']), resident_dispatch_actions=len(data['actions'])-1,
        oracle_labels_used_only_for_capacity_audit=True,
        ready_for_training=all(v['status'] == 'not_ruled_out' for p in phases.values() for v in p.values()),
        caveat='Passing is necessary, not sufficient: perfect outcome knowledge is unavailable to a real router.')


def run(args):
    output = Path(args.out)
    if output.exists():
        raise FileExistsError('Never overwrite a capacity certificate')
    data_hash = sha256(args.dataset)
    data = torch.load(args.dataset, map_location='cpu', weights_only=True)
    validate_dataset(data, data['config'])
    torch.set_num_threads(data['config']['cpu_threads'])
    evaluation = same_stream_quality_reference(data) if args.quality_reference == 'same_stream' else None
    report = dict(quality_feasibility(data, evaluation_reference=evaluation),
                  dataset_sha256=data_hash, device='cpu', weights_updated=False)
    if sha256(args.dataset) != data_hash:
        raise RuntimeError('Read-only audit input changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='artifacts/multinode/stage1_v1/replay.pt')
    parser.add_argument('--out', required=True)
    parser.add_argument('--quality-reference', choices=['training_absolute', 'same_stream'], default='training_absolute')
    result = run(parser.parse_args())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['ready_for_training'] else 2)
