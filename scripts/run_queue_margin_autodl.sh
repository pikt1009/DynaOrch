#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
CONFIG="${CONFIG:-configs/multinode_routing_predicted_runner_up_matched.yaml}"
MODE="${MODE:-evaluate}"
if [[ "$MODE" != evaluate && "$MODE" != train ]]; then
  printf 'MODE must be evaluate or train\n' >&2
  exit 2
fi
export DEVICE
mkdir -p logs

"$PYTHON" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import torch
import pandas, pyarrow, yaml, pydantic, scipy

manifest = json.loads(Path('delivery/queue_margin_manifest_20261023.json').read_text(encoding='utf-8'))
for item in manifest['files']:
    path = Path(item['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise SystemExit('Updated source hash mismatch: '+str(path))
for item in manifest['existing_inputs']+manifest['existing_sources']:
    path = Path(item['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise SystemExit('Existing input missing or changed: '+str(path))
if os.environ['DEVICE'] not in ('cpu', 'cuda'):
    raise SystemExit('DEVICE must be cpu or cuda')
if os.environ['DEVICE'] == 'cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; select a GPU instance before running')
print('Python:', sys.executable, 'Torch:', torch.__version__)
print('Device:', os.environ['DEVICE'])
if os.environ['DEVICE'] == 'cuda':
    print('GPU:', torch.cuda.get_device_name(0))
print('Updated code and existing inputs verified')
PY

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUT="runs/routing/guarded_comparison_${MODE}_${DEVICE}_${RUN_ID}"
LOG="logs/guarded_comparison_${MODE}_${DEVICE}_${RUN_ID}.log"
printf 'Output: %s\nLog: %s\n' "$OUT" "$LOG"
if [[ "$MODE" == evaluate ]]; then
  if [[ -z "${CHECKPOINT:-}" ]]; then
    CHECKPOINT="$("$PYTHON" - <<'PY'
from pathlib import Path
import torch

paths = sorted(Path('runs/routing').glob('predicted_runner_up_cuda_*/best.pt'),
               key=lambda path: (path.stat().st_mtime, path.as_posix()), reverse=True)
for path in paths:
    state = torch.load(path, map_location='cpu', weights_only=True)
    binding = state.get('binding', {})
    if (binding.get('quality_guard_scope') == 'predicted_runner_up'
            and binding.get('dataset_sha256') == 'd12f7b85b4b12c103ad4a741cdadc26939fc9843a12dd5f81037cf1a7ca56f95'
            and binding.get('world_model_sha256') == 'b9deaa234707c3ab3f6cf3aa6d446654d2193ac8eff628b438dc6f2dae73d41f'):
        print(path.as_posix())
        break
else:
    raise SystemExit('No matching prior GPU checkpoint; set CHECKPOINT explicitly, or MODE=train')
PY
)"
  fi
  printf 'Frozen checkpoint (no training): %s\n' "$CHECKPOINT"
  "$PYTHON" -m wmsched_llm.multinode.routing \
    --config "$CONFIG" \
    --dataset artifacts/multinode/stage1_v1/replay.pt \
    --device "$DEVICE" --evaluate-only --with-matched-controls \
    --checkpoint "$CHECKPOINT" --out-dir "$OUT" 2>&1 | tee "$LOG"
  "$PYTHON" - "$OUT/metrics.json" <<'PY'
import json
import sys
report = json.load(open(sys.argv[1], encoding='utf-8'))
assert not report['weights_updated']
print('Frozen matched controls saved; quality satisfied:', report['quality_constraint']['satisfied'])
raise SystemExit(0 if report['quality_constraint']['satisfied'] else 3)
PY
else
  "$PYTHON" -m wmsched_llm.multinode.experiment \
    --config "$CONFIG" \
    --dataset artifacts/multinode/stage1_v1/replay.pt \
    --device "$DEVICE" \
    --out-dir "$OUT" 2>&1 | tee "$LOG"
  printf 'Finished training and frozen checks: %s/summary.json\n' "$OUT"
fi
