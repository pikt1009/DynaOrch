#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mkdir -p logs
BUNDLE="${1:-frozen_routing_test_bundle_20261026_103837.zip}"
if [ ! -f "$BUNDLE" ]; then
  printf 'Missing existing frozen artifact export: %s\n' "$BUNDLE" >&2
  exit 1
fi
DEVICE="${DEVICE:-$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUT="runs/routing/frozen_test_${DEVICE}_${RUN_ID}"
LOG="logs/frozen_test_${DEVICE}_${RUN_ID}.log"
printf 'Frozen evaluation only; device=%s\nOutput: %s\nLog: %s\n' "$DEVICE" "$OUT" "$LOG"
python -u -m wmsched_llm.multinode.heldout \
  --bundle-zip "$BUNDLE" \
  --device "$DEVICE" \
  --out-dir "$OUT" \
  2>&1 | tee "$LOG"
printf 'Return files: %s/summary.csv and %s/summary.json\n' "$OUT" "$OUT"
