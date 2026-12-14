#!/usr/bin/env bash
# One-command inference runner for our 9th-place HOTOSM African Highway Segmentation solution.
#
# Modes:
#   ensemble : (Default, CPU ~30s) Reproduces exact 9th-place v13 submission (0.62768 LB) from
#              saved per-model probability mosaics in inference/ensemble_maps/.
#   weights  : (GPU) Runs full end-to-end PyTorch sliding-window D4-TTA inference straight from
#              our trained 6.91B SAT-7B r=64 CoANet-32ch checkpoint in inference/weights/.
#
# Usage:
#   bash inference/run_inference.sh ensemble /path/to/zindi [outputs/submission_v13_9th_place.csv]
#   bash inference/run_inference.sh weights  /path/to/zindi [outputs/submission_sat7b_weights.csv]
set -euo pipefail

MODE="${1:-ensemble}"
DATA_DIR="${2:?Usage: bash inference/run_inference.sh <ensemble|weights> /path/to/zindi [out_csv]}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${MODE}" == "ensemble" ]]; then
  OUT_CSV="${3:-${REPO_ROOT}/outputs/submission_v13_9th_place.csv}"
  python -u "${SCRIPT_DIR}/predict_ensemble.py" \
    --data-dir "${DATA_DIR}" \
    --maps-root "${SCRIPT_DIR}/ensemble_maps" \
    --out-csv "${OUT_CSV}"
elif [[ "${MODE}" == "weights" ]]; then
  OUT_CSV="${3:-${REPO_ROOT}/outputs/submission_sat7b_weights.csv}"
  python -u "${SCRIPT_DIR}/predict_from_weights.py" \
    --data-dir "${DATA_DIR}" \
    --weights "${SCRIPT_DIR}/weights/w20_full100_sat7b_r64_sharp.pt" \
    --arch dinov3_sat7b_lora64_unetpp \
    --crop-size 768 --net-size 832 --out-channels 32 \
    --tta 4 --ms-tta 0.88 1.12 \
    --out-csv "${OUT_CSV}"
else
  echo "Unknown mode: ${MODE} (expected 'ensemble' or 'weights')" >&2
  exit 1
fi
