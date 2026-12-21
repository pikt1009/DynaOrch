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
INPUTS="artifacts/multinode/full_dispatch_inputs_20261028.pt"
INIT="artifacts/multinode/dispatch_grpo_init_20261028"
CONFIG="configs/dispatch_exact_grpo_v1.yaml"
METHOD="${1:-exact}"
if [[ "$METHOD" != exact && "$METHOD" != legacy ]]; then
  echo "Method must be exact or legacy" >&2
  exit 2
fi
python - <<'PY'
import sys
import torch, numpy, pandas, pyarrow, yaml, pydantic, sklearn, scipy
print('Python:', sys.executable, 'Torch:', torch.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. No silent CPU fallback; use local CPU verification instead.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY
COMMON=(--root "$ROOT" --inputs "$INPUTS" --components "$INIT/fit_components.pt"
  --warmstart "$INIT/warmstart.pt" --config "$CONFIG" --device cuda --method "$METHOD")
python -u -m wmsched_llm.multinode.dispatch_grpo_experiment "${COMMON[@]}" --preflight-only
RUN_ID="$(date -u +%Y%m%d_%H%M%S)_$$"
OUT="runs/routing/dispatch_grpo_${METHOD}_cuda_${RUN_ID}"
LOG="logs/dispatch_grpo_${METHOD}_cuda_${RUN_ID}.log"
echo "Output: $OUT"
echo "Live log: $LOG"
echo "FIT only; reuses calibrated warmstart. No LLM generation or CHECK/test scoring."
python -u -m wmsched_llm.multinode.dispatch_grpo_experiment "${COMMON[@]}" \
  --out-dir "$OUT" 2>&1 | tee "$LOG"
python -u -m wmsched_llm.multinode.dispatch_grpo_experiment "${COMMON[@]}" \
  --evaluate-only --checkpoint "$OUT/best.pt" --out-dir "$OUT/frozen_fit_recheck" \
  2>&1 | tee "$OUT/frozen_fit_recheck.log"
python scripts/export_dispatch_grpo_results.py --run-dir "$OUT"
echo "Return files: $OUT/summary.json and the printed diagnostic archive."
