#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SHOT="${1:-5}"
if [[ "$SHOT" != 1 && "$SHOT" != 5 ]]; then
    echo "Usage: bash scripts/train_diving48.sh [1|5] [extra train.py options]" >&2
    exit 2
fi
if (( $# > 0 )); then shift; fi
PYTHON_BIN="${PYTHON_BIN:-/home/iec/disk2/TrongTV/miniconda3/envs/manta/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/tmp/tamt_retha_no_mps}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
"$PYTHON_BIN" -B train.py --config configs/diving48.json --shot "$SHOT" --validate-data
exec "$PYTHON_BIN" -B train.py --config configs/diving48.json --shot "$SHOT" \
    --mode full --device cuda --out "runs/diving48_video/full/5way_${SHOT}shot" "$@"
