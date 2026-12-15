#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${1:-hmdb51}"
MODE="${2:-full}"
RUN_DEVICE="${RUN_DEVICE:-cuda}"
for SHOT in 1 5; do
    RUN_DIR="runs/${DATASET}/${MODE}/5way_${SHOT}shot"
    "$PYTHON_BIN" -B train.py --config "configs/${DATASET}.json" \
        --shot "$SHOT" --mode "$MODE" --device "$RUN_DEVICE" --out "$RUN_DIR"
    "$PYTHON_BIN" -B evaluate.py --config "configs/${DATASET}.json" \
        --shot "$SHOT" --mode "$MODE" --device "$RUN_DEVICE" \
        --checkpoint "$RUN_DIR/best_model.pt" --out "$RUN_DIR/novel_best"
done
