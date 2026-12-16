#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="python"
DEVICE="${DEVICE:-cuda:0}"
OUT_ROOT="${OUT_ROOT:-$ROOT/runs}"
mkdir -p "$OUT_ROOT"

# Reconstructed: the nine historical image-mode argv lines were not retained.
# Each task is deliberately a separate wipe invocation, matching the runs.
for task in U0008 U0080 U0149 U0002 U0007 U0011 U0012 U0024 U0052; do
  out="$OUT_ROOT/out_sail_image/$task"
  if [[ -e "$out" ]]; then
    printf 'Output already exists: %s\n' "$out" >&2
    exit 1
  fi
  "$PYTHON" "$ROOT/run.py" \
    --backend sail \
    --tasks "$task" --condition wipe --order-seed 0 \
    --target-mode image --out "$out" --device "$DEVICE" \
    --max-turns 300 --max-total-tokens 4000000 \
    --max-sim-steps 2000000 --max-wall-s 10800 \
    --request-timeout 600 --record-trajectory --trajectory-stride 5
done
