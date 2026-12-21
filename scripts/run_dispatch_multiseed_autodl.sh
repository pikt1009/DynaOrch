#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f /root/autodl-tmp/envs/wmsched-replay/bin/activate ]]; then
  source /root/autodl-tmp/envs/wmsched-replay/bin/activate
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mkdir -p logs

python - <<'PY'
import sys
import torch
import numpy, pandas, pyarrow, yaml, pydantic, sklearn, scipy
print('Python:', sys.executable, 'Torch:', torch.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; multi-seed GPU run was not started')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

if [[ $# -gt 1 ]]; then
  echo "Usage: bash scripts/run_dispatch_multiseed_autodl.sh [existing_batch_directory]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  OUT="$1"
  RESUME=(--resume)
  if [[ ! -f "$OUT/plan.json" ]]; then
    echo "No existing batch plan: $OUT" >&2
    exit 2
  fi
else
  RUN_ID="$(date -u +%Y%m%d_%H%M%S)_$$"
  OUT="runs/routing/dispatch_multiseed_cuda_${RUN_ID}"
  RESUME=()
fi

LOG="logs/$(basename "$OUT").log"
echo "Output: $OUT"
echo "Live log: $LOG"
python -u -m wmsched_llm.multinode.dispatch_batch \
  --root "$ROOT" \
  --inputs artifacts/multinode/full_dispatch_inputs_20261028.pt \
  --components artifacts/multinode/dispatch_grpo_init_20261028/fit_components.pt \
  --warmstart artifacts/multinode/dispatch_grpo_init_20261028/warmstart.pt \
  --config configs/dispatch_exact_grpo_v1.yaml \
  --device cuda --seeds 2026 2027 2028 \
  --out-dir "$OUT" "${RESUME[@]}" 2>&1 | tee -a "$LOG"

python scripts/export_dispatch_multiseed_results.py --run-dir "$OUT"
echo "Return: $OUT/summary.json, $OUT/summary.csv, $OUT/aggregates.csv and the diagnostic archive."
