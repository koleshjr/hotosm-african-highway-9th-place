# Trained Model Weights (`inference/weights/`)

> Large `.pt` checkpoints are excluded from Git via `.gitignore` and included locally in the Google Drive verification bundle.

| Checkpoint File | Architecture | Training Regime | Size |
|---|---|---|---:|
| `w20_full100_sat7b_r64_sharp.pt` | `facebook/dinov3-vit7b16-pretrain-sat493m` + All-Linear LoRA (`r=64`) + `HighResUNetPPHead` (`32 ch`) | 100% Train (`7,246` tiles) + `soft_v12` (`4,548` Test) + `CoANet-32ch`, `768→832`, `0.68m` band | `792 MB` |
| `w22_r2_sat7b_r64_512_832_2x.pt` | Same `6.91B SAT-7B r=64` + `HighResUNetPPHead` (`32 ch`) | Round-2 `1.63×` Super-Res (`512→832`) on `soft_v13` | `792 MB` |

Note: Only the trainable LoRA adapters (`r=64` on `q/k/v/o/up/down/gate`) and full `HighResUNetPPHead` decoder weights (~`198M` parameters) are saved in each `.pt` file. The frozen `6.91B` DINOv3-SAT-7B base weights are loaded automatically from HuggingFace (`facebook/dinov3-vit7b16-pretrain-sat493m`, requires `HF_TOKEN` with approved Meta DINOv3 access).
