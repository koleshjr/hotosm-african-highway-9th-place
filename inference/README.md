# 🚀 Inference Pipeline (`inference/`)

This directory runs **standalone inference and global mosaic vectorization** completely separated from `training/`.

It provides **two clean, verified execution modes** via `inference/run_inference.sh`:

1. **`ensemble` mode (CPU, ~30 seconds — Exact 9th-Place Reproduction)**:
   - Blends the per-model continuous Test probability mosaics of all **5 orthogonal `100%`-data `CoANet-24/32ch` champions (`82%`) + sharp 5-fold anchor (`18%`)** stored in `inference/ensemble_maps/`.
   - Runs global C priority-ordered ridge-crest thinning (`src/priority_thin.c`), sub-pixel ridge recentering, Taubin smoothing, 20 m collinear & T-junction occlusion bridging, exact `[0, 256]` per-tile clipping, and full schema/WKT verification.
   - **Verified match** (`99.997%` length match, identical `1,122` empty tiles & per-city km) to our 9th-place Zindi submission (`0.62768` LB).

2. **`weights` mode (GPU — End-to-End PyTorch Inference from `.pt` Checkpoints)**:
   - Loads our trained **`6.91B` DINOv3 SAT-7B LoRA `r=64` `CoANet-32ch`** checkpoint (`inference/weights/w20_full100_sat7b_r64_sharp.pt`, `792 MB`) directly onto GPU, runs seamless full-context overlapping sliding-window `4-TTA × 2-scale` inference on the raw `Test.csv` RGB tiles, vectorizes all 28 Test mosaics globally, and writes a verified Zindi submission CSV.

---

## 1. Included Local Weights & Ensemble Artifacts

> *(Excluded from GitHub via `.gitignore` to stay under GitHub's 100 MB limit; included directly inside the Google Drive verification zip!)*

- `inference/weights/w20_full100_sat7b_r64_sharp.pt` (`792 MB`) — Trained `6.91B SAT-7B r=64 CoANet-32ch` LoRA + `HighResUNetPPHead` weights (`768→832`, `0.68m` band).
- `inference/weights/w22_r2_sat7b_r64_512_832_2x.pt` (`792 MB`) — Trained `6.91B SAT-7B r=64 CoANet-32ch` Round-2 `1.63×` Super-Res weights (`512→832`).
- `inference/ensemble_maps/` — Compact `uint8` `(mask, ridge)` probability mosaics for all 7 `v13` ensemble components (`w20_full100_sat7b_r64_sharp`, `w21_full100_d2g_512_1008_2x`, `w20_full100_d2g_768_1008`, `w20_full100_c2h_768_1024`, `w20_full100_sam2l_768_1024`, `anchor_v10`, `anchor_w19_5f`).

---

## 2. How to Run Inference

Make sure dependencies are installed (`pip install -r requirements.txt`) and point `/path/to/zindi` to the folder containing `SampleSubmission.csv` and `images/`.

### Mode 1: Exact 9th-Place `v13` Ensemble Reproduction (CPU, ~30 seconds)
```bash
bash inference/run_inference.sh ensemble /path/to/zindi outputs/submission_v13_9th_place.csv
```

Expected verified output:
```json
{
  "file": "outputs/submission_v13_9th_place.csv",
  "sha256": "97ee5d6ba7f8920e802dc24dc32928c7c45d46a8a852e275c73861c5a61a0524",
  "rows": 4548,
  "empty_tiles": 1122,
  "non_empty_tiles": 3426,
  "max_vertices": 65,
  "total_length_px": 1156951.3
}
```

### Mode 2: End-to-End GPU Inference Directly from Trained `.pt` Weights
Requires a CUDA GPU (≥ 24 GB VRAM) and a HuggingFace token (`HF_TOKEN`) with access to `facebook/dinov3-vit7b16-pretrain-sat493m`:
```bash
export HF_TOKEN="hf_your_token_here"
bash inference/run_inference.sh weights /path/to/zindi outputs/submission_sat7b_weights.csv
```

To run the `1.63×` Super-Res SAT-7B checkpoint instead:
```bash
python -u inference/predict_from_weights.py \
  --data-dir /path/to/zindi \
  --weights inference/weights/w22_r2_sat7b_r64_512_832_2x.pt \
  --arch dinov3_sat7b_lora64_unetpp \
  --crop-size 512 --net-size 832 --stride 320 --out-channels 32 \
  --out-csv outputs/submission_sat7b_2x_weights.csv
```

---

## 3. Ensemble Weights & Calibrated Per-City Post-Processing (`inference/city_params.json`)

| Ensemble Component | Weight | Architecture / Role |
|---|---:|---|
| `w20_full100_sat7b_r64_sharp` | `0.22` | `6.91B DINOv3 SAT-7B r=64` (`CoANet-32ch`, `768→832`) |
| `w21_full100_d2g_512_1008_2x` | `0.18` | `1.15B DINOv2-Giant` `2×` Super-Res (`CoANet-32ch`, `512→1008`) |
| `w20_full100_d2g_768_1008` | `0.16` | `1.15B DINOv2-Giant` (`CoANet-24ch`, `768→1008`) |
| `w20_full100_c2h_768_1024` | `0.16` | `672M ConvNeXtV2-Huge` (`CoANet-32ch`, `768→1024`) |
| `w20_full100_sam2l_768_1024` | `0.10` | `226M SAM2-Hiera-Large` (`CoANet-32ch`, `768→1024`) |
| `anchor_v10` | `0.11` | 62-model 5-fold multi-backbone anchor |
| `anchor_w19_5f` | `0.07` | 5-fold `1024×1024` Moat-Residual `ConvNeXtV2-Large` refiner |

Calibrated hysteresis thresholds (`ridge_alpha = 0.0`, `max_bridge_m = 20.0`, `min_comp_m = 10.0`, `min_spur_m = 3.0`):
- **Freetown (`4,185` tiles)**: `t_hi = 0.64`, `t_lo = 0.30`, `shift = (0.0, 0.0) px`
- **Dandora (`205` tiles)**: `t_hi = 0.48`, `t_lo = 0.22`, `shift = (+0.8, -0.5) px`
- **Khayamandi (`158` tiles)**: `t_hi = 0.54`, `t_lo = 0.24`, `shift = (+0.5, +3.5) px`

Every generated CSV is automatically verified for: exact `4,548` rows matching `SampleSubmission.csv` ID order, blank `metres_per_pixel`, valid WKT `MULTILINESTRING` / `MULTILINESTRING EMPTY`, coordinates strictly within `[0, 256]`, and `≤ 4,096` vertices per tile.
