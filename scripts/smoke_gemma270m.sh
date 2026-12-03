#!/usr/bin/env bash
# One-seed smoke test on Gemma 3 270M: build caches for the tuning world and evaluation seed 0,
# get one KeyNet, calibrate on seed 200, and evaluate the four arms on seed 0.
# Compare with results/gemma3-270m/eval_gemma3-270m.json, per_seed["0"] (and results/smoke/).
#
#   KEYS=import bash scripts/smoke_gemma270m.sh   # released KeyNet: reproduces the published seed-0 numbers
#   KEYS=train  bash scripts/smoke_gemma270m.sh   # retrain the KeyNet with this package's recipe
set -euo pipefail
PY=${PY:-python}
KEYS=${KEYS:-import}
OUT=${OUT:-runs/smoke-$KEYS}
$PY -m onlineslotdam cache --model gemma3-270m --seeds 0 --out "$OUT"
if [ "$KEYS" = import ]; then
  $PY -m onlineslotdam import-keys --model gemma3-270m --key-seeds 0
else
  $PY -m onlineslotdam train-keys --model gemma3-270m --key-seeds 0 --out "$OUT"
fi
$PY -m onlineslotdam tune --model gemma3-270m --key-seeds 0 --out "$OUT"
$PY -m onlineslotdam eval --model gemma3-270m --seeds 0 --out "$OUT"
