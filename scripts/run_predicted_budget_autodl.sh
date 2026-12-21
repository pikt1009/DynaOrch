#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export DEVICE="${DEVICE:-cuda}"
export SEED="${SEED:-2026}"
PYTHON="${PYTHON:-python}"
mkdir -p logs
"$PYTHON" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import torch
import pandas, pyarrow, yaml, pydantic, scipy

manifest=json.loads(Path('delivery/predicted_budget_manifest_20261025.json').read_text(encoding='utf-8'))
for item in manifest['files']+manifest['existing_sources']+manifest['existing_inputs']:
    path=Path(item['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise SystemExit('Reviewed source/input missing or changed: '+str(path))
if os.environ['DEVICE'] not in ('cpu','cuda'):
    raise SystemExit('DEVICE must be cpu or cuda')
seed=int(os.environ['SEED'])
if not 0<=seed<2**63:
    raise SystemExit('Invalid policy seed')
if os.environ['DEVICE']=='cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; select a GPU instance first')
print('Python:',sys.executable,'Torch:',torch.__version__,'Device:',os.environ['DEVICE'],'Seed:',seed)
if os.environ['DEVICE']=='cuda':print('GPU:',torch.cuda.get_device_name(0))
print('Input/source preflight passed. Existing frozen models and outcomes are reused.')
PY
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUT="runs/routing/guarded_seed${SEED}_budget_${RUN_ID}"
LOG="logs/predicted_budget_${DEVICE}_${SEED}_${RUN_ID}.log"
printf 'Output: %s\nLive log: %s\n' "$OUT" "$LOG"
status=0
"$PYTHON" -m wmsched_llm.multinode.experiment \
  --config configs/multinode_routing_predicted_budget.yaml \
  --dataset artifacts/multinode/stage1_v1/replay.pt \
  --device "$DEVICE" --seed "$SEED" --out-dir "$OUT" \
  2>&1 | tee "$LOG" || status=$?
printf 'Return files: %s/summary.json and %s/risk_quality/metrics.json\n' "$OUT" "$OUT"
if [[ "$status" == 3 ]]; then
  printf 'Empirical quality qualification FAILED; keep diagnostics and do not promote this run.\n'
fi
exit "$status"
