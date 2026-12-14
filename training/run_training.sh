#!/usr/bin/env bash
# End-to-end reproducible training runner for all 5 orthogonal 100%-data CoANet-24/32ch champions.
#
# Usage:
#   export HF_TOKEN="hf_..."   # Required only for gated facebook/dinov3-vit7b16-pretrain-sat493m
#   bash training/run_training.sh /path/to/zindi [optional_soft_pseudo_dir] [optional_sat7b_init_ckpt]
set -euo pipefail

DATA_DIR="${1:?Usage: bash training/run_training.sh /path/to/zindi [soft_pseudo_dir] [sat7b_init_ckpt]}"
SOFT_DIR="${2:-}"
SAT7B_INIT="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNS_DIR="${REPO_ROOT}/runs"
CV_CSV="${SCRIPT_DIR}/cv5_spatial.csv"
TEST_CSV="${SCRIPT_DIR}/test_spatial.csv"

mkdir -p "${RUNS_DIR}"

SOFT_ARGS=()
if [[ -n "${SOFT_DIR}" && -d "${SOFT_DIR}" ]]; then
  SOFT_ARGS=(--soft-pseudo-dir "${SOFT_DIR}" --soft-pseudo-ratio 0.24 --soft-pseudo-final-ratio 0.14)
fi

COMMON_ARGS=(
  --data-dir "${DATA_DIR}"
  --cv-csv "${CV_CSV}"
  --fold -1
  --seed 42
  --ignore-outer-m 0.0
  --focal-gamma 0.0
  --pos-weight 1.0
  --tversky-beta 0.53
  --w-cldice 0.55
  --ohem-frac 0.25
  --ohem-boost 2.5
  --w-geom 0.65
  --align-shift-px 0
  --city-boost 4.0
  --prealign-cities
  --context-rgb-all
  --spacenet-ratio 0.0
  --test-tta 4
  --ms-tta 0.88 1.12
  --skip-sweep
  --predict-test "${TEST_CSV}"
)

echo "=== [1/5] Training DINOv2-Giant (768->1008, CoANet-24ch) ==="
python -u "${SCRIPT_DIR}/train_mosaic.py" \
  "${COMMON_ARGS[@]}" "${SOFT_ARGS[@]}" \
  --arch dinov2_giant_unetpp \
  --out-dir "${RUNS_DIR}/w20_full100_d2g_768_1008" \
  --crop-size 768 --net-size 1008 --out-channels 24 \
  --band-half-m 0.72 --ridge-sigma-m 0.45 \
  --batch-size 2 --grad-accum 8 --epochs 6 --samples-per-epoch 2600 \
  --head-lr 2.5e-4 --backbone-lr 1.8e-5 --layer-decay 0.88 --test-stride 384

echo "=== [2/5] Training ConvNeXtV2-Huge (768->1024, CoANet-32ch) ==="
python -u "${SCRIPT_DIR}/train_mosaic.py" \
  "${COMMON_ARGS[@]}" "${SOFT_ARGS[@]}" \
  --arch convnextv2_huge_unetpp \
  --out-dir "${RUNS_DIR}/w20_full100_c2h_768_1024" \
  --crop-size 768 --net-size 1024 --out-channels 32 \
  --band-half-m 0.68 --ridge-sigma-m 0.42 \
  --batch-size 2 --grad-accum 8 --epochs 6 --samples-per-epoch 2600 \
  --head-lr 2.5e-4 --backbone-lr 2.5e-5 --layer-decay 0.85 --test-stride 384

echo "=== [3/5] Training SAM2-Hiera-Large (768->1024, CoANet-32ch) ==="
python -u "${SCRIPT_DIR}/train_mosaic.py" \
  "${COMMON_ARGS[@]}" "${SOFT_ARGS[@]}" \
  --arch sam2_hiera_large_unetpp \
  --out-dir "${RUNS_DIR}/w20_full100_sam2l_768_1024" \
  --crop-size 768 --net-size 1024 --out-channels 32 \
  --band-half-m 0.68 --ridge-sigma-m 0.42 \
  --batch-size 2 --grad-accum 8 --epochs 6 --samples-per-epoch 2600 \
  --head-lr 2.5e-4 --backbone-lr 2.0e-5 --layer-decay 0.88 --test-stride 384

echo "=== [4/5] Training DINOv2-Giant 2x Super-Res (512->1008, 0.15 m/px, CoANet-32ch) ==="
python -u "${SCRIPT_DIR}/train_mosaic.py" \
  "${COMMON_ARGS[@]}" "${SOFT_ARGS[@]}" \
  --arch dinov2_giant_unetpp \
  --out-dir "${RUNS_DIR}/w21_full100_d2g_512_1008_2x" \
  --crop-size 512 --net-size 1008 --out-channels 32 \
  --band-half-m 0.68 --ridge-sigma-m 0.42 \
  --batch-size 2 --grad-accum 8 --epochs 6 --samples-per-epoch 2800 \
  --head-lr 2.5e-4 --backbone-lr 1.8e-5 --layer-decay 0.88 --test-stride 256

echo "=== [5/5] Training DINOv3 SAT-7B LoRA r=64 (768->832, CoANet-32ch) ==="
RESUME_ARGS=()
if [[ -n "${SAT7B_INIT}" && -f "${SAT7B_INIT}" ]]; then
  RESUME_ARGS=(--resume-weights "${SAT7B_INIT}")
fi
python -u "${SCRIPT_DIR}/train_mosaic.py" \
  "${COMMON_ARGS[@]}" "${SOFT_ARGS[@]}" "${RESUME_ARGS[@]}" \
  --arch dinov3_sat7b_lora64_unetpp \
  --out-dir "${RUNS_DIR}/w20_full100_sat7b_r64_sharp" \
  --crop-size 768 --net-size 832 --out-channels 32 \
  --band-half-m 0.68 --ridge-sigma-m 0.42 \
  --batch-size 1 --grad-accum 16 --epochs 4 --samples-per-epoch 2000 \
  --head-lr 2.5e-4 --backbone-lr 1.2e-4 --layer-decay 0.95 --test-stride 384

echo "All 5 champions finished! Checkpoints and test_maps saved under ${RUNS_DIR}."
