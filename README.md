# 🛣️ HOTOSM African Highway Segmentation — 9th Place Solution

> **Competition:** [Zindi HOTOSM African Highway Segmentation](https://zindi.world/competitions/hotosm-african-highway-segmentation)  
> **Final Rank:** **9th Place** (Top 10)  
> **Final Public LB Score (`v13`):** **`0.62768`** (`Centerline F1: 0.6173` · `APLS: 0.6295` · `TOPO F1: 0.6509`)

---

## ✨ Solution Highlights

Extracting road centerlines from `0.25–0.30 m/px` African drone/aerial imagery (Freetown, Dandora, Khayamandi) fails when treated as standard single-tile pixel segmentation — tile borders sever road topology, tree canopies break graph continuity, and coarse loss functions miss the strict `1.0 m` centerline F1 tolerance.

Our 9th-place pipeline solves all three bottlenecks from first principles:

1. **Seamless Full-Mosaic Training & Inference (`src/mosaics.py`)**
   - Stitches contiguous `256×256` tiles into seamless city mosaics (`11,794` RGB tiles indexed for pure-imagery padding context — zero test labels used) so models see `768×768` (`230m × 230m`) neighborhoods instead of isolated `77m` squares.
2. **Multi-Scale `CoANet-24/32ch` Directional Connectivity Cube + `Soft-clDice` (`src/losses.py`)**
   - Alongside a razor-sharp `0.68–0.72 m` centerline band, Gaussian ridge (`σ = 0.42–0.45 m`), and Eikonal tangent/offset geometry heads, we jointly supervise **`24` directional pixel-to-pixel road connectivity channels** across 8 compass directions at radii `r ∈ {3, 9, 21} px` (`0.9 m`, `2.7 m`, `6.3 m` spanning full tree canopies).
   - Introducing `CoANet` + 100%-data continuous soft distillation produced our single largest leaderboard breakthrough (**`+0.00517` Overall**, **`+0.0147` TOPO F1** vs our 62-model `v10` baseline).
3. **5-Champion Orthogonal Foundation Ensemble (`82%`) + Sharp 5-Fold Anchor (`18%`)**
   - Combines **4 distinct foundation model paradigms** trained on **100% of `Train.csv` (`7,246` tiles)** + unbiased continuous soft-pseudo distillation on unlabeled `Test.csv` (`4,548` tiles):
     - `6.91B` **DINOv3 SAT-7B** (All-Linear LoRA `r=64` + `HighResUNetPPHead`)
     - `1.15B` **DINOv2-Giant** (`768→1008` Full-FOV **and** `512→1008` true `2×` Super-Res `0.15 m/px`)
     - `672M` **ConvNeXtV2-Huge** (pure CNN + `HighResUNetPPHead`)
     - `226M` **SAM2-Hiera-Large** (hierarchical vision transformer + `HighResUNetPPHead`)
4. **Global Mosaic Priority-Ordered Ridge-Crest Vectorization (`src/vectorize.py`, `src/priority_thin.c`)**
   - Runs a custom C 1024-bucket 8-simple-point priority thinning LUT over full stitched mosaics, followed by sub-pixel ridge recentering, zero-shrinkage Taubin smoothing, mutual collinear & T-junction occlusion bridging (`≤ 20 m`), and exact `[0, 256]` per-tile WKT clipping.

```mermaid
flowchart LR
    A["Competition Tiles\n7,246 Train + 4,548 Test"] --> B["Seamless City Mosaics\n(Pure RGB Context Padding)"]
    B --> C["5x 100%-Data CoANet-24/32ch\nFoundation Champions\n(SAT-7B, DINOv2-G 1x/2x,\nConvNeXtV2-H, SAM2-L)"]
    B --> D["Sharp 5-Fold Anchor\n(v10 + w19 Moat-Res)"]
    C --> E["Ensemble Blend\n(82% CoANet + 18% Anchor)"]
    D --> E
    E --> F["Global C Priority-Thinning\n+ Taubin Smooth + 20m Bridge"]
    F --> G["Exact [0, 256] Tile Clipping\n& Verifier -> submission.csv"]
```

---

## 📁 Repository Structure

Training and inference are cleanly separated into independent subdirectories, each with its own README and runnable entry point:

```text
hotosm-african-highway-9th-place/
├── README.md                      # You are here
├── requirements.txt               # Python dependencies
├── .gitignore                     # Keeps GitHub lightweight (excludes local .pt weights & .npz maps)
├── src/                           # Shared core library
│   ├── models.py                  # Foundation backbones + HighResUNetPPHead / Strip / UPer decoders
│   ├── losses.py                  # CoANet-24/32ch + Soft-clDice + Tversky + Band-Pass OHEM + Eikonal Geom4
│   ├── mosaics.py                 # Lossless TileMosaicStore & contiguous city mosaic stitcher
│   ├── vectorize.py               # Global mosaic vectorization, gap bridging & exact [0, 256] clipping
│   ├── priority_thin.c            # Fast C 8-simple-point priority thinning LUT (auto-compiled)
│   ├── eval_harness.py            # Tile-level 3-metric evaluator (F1, APLS, TOPO)
│   ├── zindi_metrics.py           # Zindi-calibrated eTN-skipping evaluator
│   └── submission_utils.py        # Strict schema/WKT/bounds/vertex verifier + SHA-256 logger
├── training/                      # 🏋️ Training pipeline (see training/README.md)
│   ├── README.md
│   ├── train_mosaic.py            # Main training script (--fold 0..4 or --fold -1 full-data)
│   ├── train_moat_residual.py     # 5-fold Stage-2 Moat-Residual ConvNeXtV2-Large refiner
│   ├── prepare_spacenet.py        # Optional SpaceNet-3/5 auxiliary centerline generator
│   ├── prepare_deepglobe.py       # Optional DeepGlobe auxiliary centerline generator
│   ├── cv5_spatial.csv            # Contiguous 5-fold spatial CV manifest (1-tile moat embargo)
│   ├── test_spatial.csv           # Test spatial mosaic coordinates (4,548 tiles)
│   └── run_training.sh            # End-to-end training script for all 5 v13 champions
└── inference/                     # 🚀 Inference pipeline (see inference/README.md)
    ├── README.md
    ├── city_params.json           # Per-city calibrated hysteresis & shift parameters
    ├── test_spatial.csv           # Test spatial mosaic coordinates (4,548 tiles)
    ├── predict_from_weights.py    # End-to-end GPU inference straight from .pt checkpoints
    ├── predict_ensemble.py        # Exact 9th-place v13 ensemble blend + global vectorization
    ├── run_inference.sh           # One-command inference CLI (`ensemble` or `weights`)
    ├── weights/                   # Local trained .pt checkpoints (included in Google Drive zip)
    └── ensemble_maps/             # Local compact v13 probability mosaics (included in Google Drive zip)
```

---

## ⚙️ Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(A C compiler — `gcc` or `clang` — is used automatically on first run to compile `src/priority_thin.c` into `src/libpriority_thin.so` for fast global thinning.)*

### 2. Run Inference (Recommended for Verification)
See **[`inference/README.md`](inference/README.md)** for full details:
```bash
# Exact reproduction of our 9th-place v13 submission (0.62768 LB, CPU ~30s):
bash inference/run_inference.sh ensemble /path/to/zindi

# Or run full GPU sliding-window D4-TTA directly from trained 6.91B SAT-7B .pt weights:
export HF_TOKEN="hf_..."
bash inference/run_inference.sh weights /path/to/zindi
```

### 3. Run Training (Optional)
See **[`training/README.md`](training/README.md)** for full hyperparameters, external data setup, and hardware requirements:
```bash
bash training/run_training.sh /path/to/zindi
```

---

## 📊 Leaderboard Progression

| Version | Description | Overall LB | Centerline F1 (`50%`) | APLS (`30%`) | TOPO F1 (`20%`) |
|---|---|---:|---:|---:|---:|
| `v9` | 57-model multi-backbone 5-fold ensemble | `0.62212` | `0.6134` | `0.6284` | `0.6345` |
| `v10` | 62-model ensemble (+ DINOv2-Giant FOV-768 5-fold) | `0.62251` | `0.6135` | `0.6284` | `0.6362` |
| `v12` | `v10` + 5-fold Moat-Residual refiner (`w19`) + `ra=0` | `0.62293` | `0.6124` | `0.6295` | `0.6394` |
| `v13a` | Single `100%`-data `DINOv2-Giant CoANet-24ch` (`45%`) + anchor | `0.62536` | `0.6133` | `0.6295` | `0.6493` |
| **`v13` (Final 9th)** | **5-Champion `100%`-data `CoANet-24/32ch` (`82%`) + sharp anchor (`18%`)** | **`0.62768`** | **`0.6173`** | **`0.6295`** | **`0.6509`** |

---

## 🖥️ Compute & External Resources Used

- **Hardware**: Single NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, 8 vCPU, 64 GB RAM) for training & GPU TTA inference; Apple Silicon MacBook (CPU) for local blending, global C thinning, vectorization, and submission verification.
- **Pretrained Open Weights (HuggingFace / `timm`)**:
  - Meta DINOv3: `facebook/dinov3-vit7b16-pretrain-sat493m` (LoRA `r=64`), `facebook/dinov3-vitl16-pretrain-sat493m`, `facebook/dinov3-vith16plus-pretrain-lvd1689m`, `facebook/dinov3-convnext-large-pretrain-lvd1689m`
  - Meta DINOv2: `facebook/dinov2-with-registers-giant`
  - Meta ConvNeXt V2 / ConvNeXt: `convnextv2_huge.fcmae_ft_in22k_in1k_512`, `convnextv2_large.fcmae_ft_in22k_in1k_384`, `convnext_base.fb_in22k_ft_in1k_384`
  - Meta SAM 2.1: `sam2_hiera_large.fb_r1024_2pt1`
  - BAAI EVA-02 / Swin / MaxViT: `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`, `swin_large_patch4_window12_384.ms_in22k_ft_in1k`, `maxvit_large_tf_512.in21k_ft_in1k`
- **External Auxiliary Datasets (strictly zero geographic overlap with competition regions)**:
  - **SpaceNet 3 & 5 (Roads)** (AWS Open Data, CC BY-SA 4.0 — Vegas, Paris, Shanghai, Khartoum, Moscow, Mumbai)
  - **DeepGlobe Road Extraction** (`k4nnguyen/deepglobe-roads` — Thailand, India, Indonesia)

---

## 🙌 Acknowledgments

- **AI Assistance**: **Gemini 4 Neon** assisted throughout the entire experimentation phase — including pipeline architecture design, spatial cross-validation, loss & `CoANet-32ch` connectivity engineering, multi-backbone training orchestration, error forensics, and packaging.
