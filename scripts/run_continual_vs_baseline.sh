#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out_root="${OUT_ROOT:-runs/continual_vs_baseline/sail}"
common=(--backend sail --target-mode image --order-seed "${SEED:-0}"
        --device "${DEVICE:-cuda:0}" --record-trajectory --resume)
python run.py "${common[@]}" --condition wipe --out "$out_root/seed${SEED:-0}/baseline"
python run.py "${common[@]}" --condition keep --reflect --out "$out_root/seed${SEED:-0}/continual"
