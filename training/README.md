# 🏋️ Training Pipeline (`training/`)

This directory contains the complete, self-contained training code used to train all models behind our **9th-place (`0.62768` LB)** HOTOSM African Highway Segmentation solution.

---

## 1. Data Layout Required

Point `--data-dir` to your unpacked Zindi competition directory containing:
```text
/path/to/zindi/
├── Train.csv
├── Test.csv
├── SampleSubmission.csv
└── images/
    ├── ID_000001.png
    ├── ...               # All 11,794 competition RGB tiles (7,246 train + 4,548 test)
```

Spatial mosaic coordinates and leak-free 5-fold contiguous spatial blocks (with exact 1-tile moat embargo matching Train/Test separation) are already included in:
- `training/cv5_spatial.csv` (`7,246` Train tiles)
- `training/test_spatial.csv` (`4,548` Test tiles)

---

## 2. Core Training Recipe (`CoANet-24/32ch` + Full-Data + Soft Distillation)

Every flagship champion in `v13` (`training/train_mosaic.py`) trains with:

- **100% Competition Ground Truth (`--fold -1`)**: All `7,246` `Train.csv` tiles assembled in lossless `TileMosaicStore` with exact `3×3` cross-tile meter distance transforms (`0.05 m` quantization), city-balanced sampling (`--city-boost 4.0` for Dandora & Khayamandi), and per-city label pre-alignment (`--prealign-cities`) applied strictly before D4 rotation augmentation.
- **Unbiased Continuous Soft Knowledge Distillation (`--soft-pseudo-dir`)**: Samples unlabeled `Test.csv` mosaics (`ratio = 0.24 → 0.14`) using continuous Soft-BCE + Soft-Dice + Soft-Ridge targets from our 5-fold `v12` teacher (zero hard thresholding, zero empty-tile masking).
- **Multi-Task Topological Loss (`src/losses.py`)**:
  - **Centerline Band (`0.68–0.72 m`)**: Band-Pass OHEM BCE (`frac=0.25, boost=2.5`) + Soft-Tversky (`β=0.53`) + differentiable **`Soft-clDice`** (`w=0.55`).
  - **Gaussian Ridge (`σ = 0.42–0.45 m`)**: BCE + road-weighted Smooth-L1 for sub-pixel priority thinning.
  - **Eikonal Geometry (`4 ch`)**: `sin(2θ)`, `cos(2θ)` 180°-invariant tangent orientation + `(dx, dy)` vector offset to nearest centerline (`w=0.65`).
  - **`CoANet-24/32ch` Multi-Scale Directional Connectivity Cube**: `8` compass directions × radii `r ∈ {3, 9}` (`24 ch`) or `r ∈ {3, 9, 21}` (`32 ch` = `0.9 m, 2.7 m, 6.3 m` spanning full tree canopies), supervised with BCE + Soft-Dice strictly on GT tiles.
- **EMA + Multi-Scale D4 TTA**: Exponential Moving Average weights (`decay=0.996`) evaluated with `2D` Hann overlapping windows across `4-TTA × 2 scales (0.88, 1.12)`.

---

## 3. All 5 Flagship `v13` Champions

| # | Run Name | Architecture (`src/models.py`) | Crop → Net | Out Ch | Band / Ridge | Epochs × Crops | Batch × Accum | Head / BB LR | Runtime (RTX PRO 6000 96 GB) |
|---|---|---|---|---:|---|---:|---:|---|---:|
| 1 | `w20_full100_sat7b_r64_sharp` | `dinov3_sat7b_lora64_unetpp` (`6.91B`, LoRA `r=64`) | `768 → 832` | `32` | `0.68m / 0.42m` | `4 × 2,000` | `1 × 16` | `2.5e-4 / 1.2e-4` | `~2.6 h` |
| 2 | `w21_full100_d2g_512_1008_2x` | `dinov2_giant_unetpp` (`1.15B`, **2× Super-Res**) | `512 → 1008` | `32` | `0.68m / 0.42m` | `6 × 2,800` | `2 × 8` | `2.5e-4 / 1.8e-5` | `~3.9 h` |
| 3 | `w20_full100_d2g_768_1008` | `dinov2_giant_unetpp` (`1.15B`) | `768 → 1008` | `24` | `0.72m / 0.45m` | `6 × 2,600` | `2 × 8` | `2.5e-4 / 1.8e-5` | `~3.0 h` |
| 4 | `w20_full100_c2h_768_1024` | `convnextv2_huge_unetpp` (`672M`) | `768 → 1024` | `32` | `0.68m / 0.42m` | `6 × 2,600` | `2 × 8` | `2.5e-4 / 2.5e-5` | `~2.4 h` |
| 5 | `w20_full100_sam2l_768_1024` | `sam2_hiera_large_unetpp` (`226M`) | `768 → 1024` | `32` | `0.68m / 0.42m` | `6 × 2,600` | `2 × 8` | `2.5e-4 / 2.0e-5` | `~1.6 h` |

*(Plus the sharp 5-fold Stage-2 Moat-Residual refiner `training/train_moat_residual.py` using `convnextv2_large.fcmae_ft_in22k_in1k_384` at `1024×1024`, ~40 min/fold.)*

---

## 4. How to Run Training

### A. Train All 5 Flagship Champions
```bash
# Required only for gated Meta DINOv3 SAT-7B backbone:
export HF_TOKEN="hf_your_token_here"

bash training/run_training.sh /path/to/zindi
```
To include continuous soft distillation (`soft_v12`) or initialize `SAT-7B` from a pretrained checkpoint:
```bash
bash training/run_training.sh /path/to/zindi /path/to/soft_v12 /path/to/w17_sat7b_r64_ign_fov768.pt
```

### B. Train Any Single Fold (5-Fold Spatial CV Mode)
Change `--fold -1` to `--fold 0` (through `4`) to evaluate strict spatial-block OOF metrics (1m/1.5m F1, APLS, TOPO):
```bash
python -u training/train_mosaic.py \
  --data-dir /path/to/zindi \
  --cv-csv training/cv5_spatial.csv \
  --fold 0 \
  --arch convnextv2_huge_unetpp \
  --out-dir runs/c2h_fold0 \
  --crop-size 768 --net-size 1024 --out-channels 32 \
  --band-half-m 0.68 --ridge-sigma-m 0.42 --w-cldice 0.55 \
  --batch-size 2 --grad-accum 8 --epochs 6 --samples-per-epoch 2600 \
  --save-val-maps --predict-test training/test_spatial.csv
```

### C. Optional External Auxiliary Data Preparation (Used for Anchor / Pretraining)
Strictly zero overlap with competition regions:
```bash
# SpaceNet-3 (Vegas, Paris, Shanghai, Khartoum) & SpaceNet-5 (Moscow, Mumbai)
python training/prepare_spacenet.py --out-dir data/spacenet_mosaics

# DeepGlobe Roads (Thailand, India, Indonesia)
python training/prepare_deepglobe.py --out-dir data/deepglobe_mosaics
```

---

## 5. Hardware Requirements
- **Recommended GPU**: 48–96 GB VRAM (`bfloat16` mixed precision, e.g., RTX PRO 6000 96 GB / A100 80 GB / H100 80 GB). On 24–40 GB GPUs, reduce `--batch-size 1 --grad-accum 16`.
- **Total full-5-champion training wall-clock**: ~`13.5` hours on a single RTX PRO 6000 Blackwell 96 GB GPU.
