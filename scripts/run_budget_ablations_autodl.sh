#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export DEVICE="${DEVICE:-cuda}"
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

manifest=json.loads(Path('delivery/budget_ablations_runtime_20261025.json').read_text(encoding='utf-8'))
for item in manifest['files']+manifest['required_sources']+manifest['required_inputs']:
    path=Path(item['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise SystemExit('Reviewed source/input missing or changed: '+str(path))
if os.environ['DEVICE'] not in ('cpu','cuda'):
    raise SystemExit('DEVICE must be cpu or cuda')
if os.environ['DEVICE']=='cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; select a GPU instance first')
print('Python:',sys.executable,'Torch:',torch.__version__,'Device:',os.environ['DEVICE'])
if os.environ['DEVICE']=='cuda': print('GPU:',torch.cuda.get_device_name(0))
print('Preflight passed; 9 ablation jobs; existing complete-method references are reused.')
PY
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUT="runs/routing/budget_ablations_${DEVICE}_${RUN_ID}"
LOG="logs/budget_ablations_${DEVICE}_${RUN_ID}.log"
printf 'Output: %s\nBatch log: %s\nPer-job logs: %s/CONTROL_seedSEED.log\n' "$OUT" "$LOG" "$OUT"
status=0
"$PYTHON" -m wmsched_llm.multinode.budget_ablations \
  --device "$DEVICE" --seeds 2026 2027 2028 --out-dir "$OUT" \
  2>&1 | tee "$LOG" || status=$?
printf 'Return files: %s/summary.csv and %s/summary.json\n' "$OUT" "$OUT"
if [[ "$status" == 3 ]]; then
  printf 'One or more controls failed quality/process checks; every result was retained.\n'
fi
exit "$status"
