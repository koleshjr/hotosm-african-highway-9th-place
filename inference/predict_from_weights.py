"""Standalone GPU inference directly from trained .pt checkpoints -> probability maps -> verified Zindi CSV.

Supports running any trained checkpoint(s) (single model or multi-checkpoint ensemble) on raw Test.csv RGB tiles
with seamless full-context RGB stitching, 2D Hann overlapping sliding windows, multi-scale D4 TTA, and global
priority-thinning vectorization.

Example (using our included 6.91B SAT-7B r=64 CoANet-32ch weights):
  python inference/predict_from_weights.py \
      --data-dir /path/to/zindi \
      --weights inference/weights/w20_full100_sat7b_r64_sharp.pt \
      --arch dinov3_sat7b_lora64_unetpp \
      --crop-size 768 --net-size 832 --out-channels 32 \
      --out-csv outputs/submission_from_weights.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from models import build_model
from mosaics import FILL_RGB, build_mosaics, build_rgb_context_index, load_test_rows
from submission_utils import vectorize_city_mosaic, verify_and_write_submission
from vectorize import clip_mosaic_to_tiles


def _hann2d(size):
    w = np.hanning(size).astype(np.float32)
    w = np.maximum(w, 0.05)
    return np.outer(w, w)


@torch.inference_mode()
def predict_mosaic_sliding(model, mosaic, win_size=768, stride=384, batch_size=4, tta=4, net_size=832,
                           device="cuda", context_rgb_index=None):
    model.eval()
    H, W = mosaic["H"], mosaic["W"]
    pad_t = win_size // 4
    pad_l = win_size // 4
    pad_b = max(win_size // 4, win_size - H)
    pad_r = max(win_size // 4, win_size - W)
    pH, pW = H + pad_t + pad_b, W + pad_l + pad_r

    canvas = np.empty((pH, pW, 3), dtype=np.uint8)
    canvas[:, :] = FILL_RGB
    canvas[pad_t:pad_t + H, pad_l:pad_l + W] = mosaic["rgb"]
    val_pad = np.zeros((pH, pW), dtype=bool)
    val_pad[pad_t:pad_t + H, pad_l:pad_l + W] = mosaic["valid"]

    if context_rgb_index:
        src = mosaic["source"]
        px0_g = mosaic["x0"] * 256 - pad_l
        py0_g = mosaic["y0"] * 256 - pad_t
        for gy in range(py0_g // 256, (py0_g + pH - 1) // 256 + 1):
            ty0 = gy * 256
            sy0, sy1 = max(py0_g, ty0), min(py0_g + pH, ty0 + 256)
            if sy1 <= sy0:
                continue
            dy0, dy1 = sy0 - py0_g, sy1 - py0_g
            ly0, ly1 = sy0 - ty0, sy1 - ty0
            for gx in range(px0_g // 256, (px0_g + pW - 1) // 256 + 1):
                p = context_rgb_index.get((src, gx, gy))
                if p is None:
                    continue
                tx0 = gx * 256
                sx0, sx1 = max(px0_g, tx0), min(px0_g + pW, tx0 + 256)
                if sx1 <= sx0:
                    continue
                dx0, dx1 = sx0 - px0_g, sx1 - px0_g
                lx0, lx1 = sx0 - tx0, sx1 - tx0
                sub_val = val_pad[dy0:dy1, dx0:dx1]
                if sub_val.all():
                    continue
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                canvas[dy0:dy1, dx0:dx1] = np.where(sub_val[..., None], canvas[dy0:dy1, dx0:dx1], arr[ly0:ly1, lx0:lx1])

    ys = list(range(0, max(1, pH - win_size + 1), stride))
    if ys[-1] + win_size < pH:
        ys.append(pH - win_size)
    xs = list(range(0, max(1, pW - win_size + 1), stride))
    if xs[-1] + win_size < pW:
        xs.append(pW - win_size)
    coords = [(y, x) for y in ys for x in xs if val_pad[y:y + win_size, x:x + win_size].any()]

    acc = np.zeros((2, pH, pW), dtype=np.float32)
    wsum = np.zeros((pH, pW), dtype=np.float32)
    hann = _hann2d(win_size)
    views = [(0, False)] if tta == 1 else ([(k, False) for k in range(4)] if tta == 4 else [(k, f) for f in (False, True) for k in range(4)])

    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        imgs = np.stack([canvas[y:y + win_size, x:x + win_size] for y, x in chunk], axis=0)
        batch = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(255.0)
        batch_in = F.interpolate(batch, size=(net_size, net_size), mode="bilinear", align_corners=False) if net_size != win_size else batch
        pred_sum = torch.zeros((len(chunk), 2, win_size, win_size), device=device, dtype=torch.float32)
        for k, flip in views:
            x_in = batch_in.flip(-1) if flip else batch_in
            if k:
                x_in = torch.rot90(x_in, k, (-2, -1))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(x_in)[:, :2]
            if net_size != win_size:
                logits = F.interpolate(logits.float(), size=(win_size, win_size), mode="bilinear", align_corners=False)
            else:
                logits = logits.float()
            probs = logits.sigmoid()
            if k:
                probs = torch.rot90(probs, -k, (-2, -1))
            if flip:
                probs = probs.flip(-1)
            pred_sum += probs
        pred_np = (pred_sum / len(views)).cpu().numpy()
        for bi, (y, x) in enumerate(chunk):
            acc[0, y:y + win_size, x:x + win_size] += pred_np[bi, 0] * hann
            acc[1, y:y + win_size, x:x + win_size] += pred_np[bi, 1] * hann
            wsum[y:y + win_size, x:x + win_size] += hann

    wsum = np.maximum(wsum, 1e-6)
    pm = (acc[0] / wsum)[pad_t:pad_t + H, pad_l:pad_l + W].astype(np.float32)
    pr = (acc[1] / wsum)[pad_t:pad_t + H, pad_l:pad_l + W].astype(np.float32)
    return pm, pr


def predict_multiscale(model, mosaic, win_size, stride, batch_size, tta, net_size, ms_scales, device, ctx_rgb):
    pm_acc = pr_acc = None
    for sc in ms_scales:
        ws = max(256, int(round(win_size * sc / 32.0)) * 32)
        st = max(128, int(round(stride * sc / 32.0)) * 32)
        pm, pr = predict_mosaic_sliding(model, mosaic, win_size=ws, stride=st, batch_size=batch_size,
                                        tta=tta, net_size=net_size, device=device, context_rgb_index=ctx_rgb)
        if pm_acc is None:
            pm_acc, pr_acc = pm / len(ms_scales), pr / len(ms_scales)
        else:
            pm_acc += pm / len(ms_scales)
            pr_acc += pr / len(ms_scales)
    return pm_acc, pr_acc


def main():
    p = argparse.ArgumentParser(description="Standalone GPU inference from trained .pt checkpoint -> verified Zindi CSV")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with images/, SampleSubmission.csv")
    p.add_argument("--test-csv", type=Path, default=REPO_ROOT / "inference/test_spatial.csv")
    p.add_argument("--cv-csv", type=Path, default=REPO_ROOT / "training/cv5_spatial.csv", help="Optional for seamless context RGB stitching (pure RGB only, zero labels)")
    p.add_argument("--city-params", type=Path, default=REPO_ROOT / "inference/city_params.json")
    p.add_argument("--weights", type=Path, default=REPO_ROOT / "inference/weights/w20_full100_sat7b_r64_sharp.pt")
    p.add_argument("--arch", type=str, default="dinov3_sat7b_lora64_unetpp")
    p.add_argument("--out-channels", type=int, default=32)
    p.add_argument("--crop-size", type=int, default=768)
    p.add_argument("--net-size", type=int, default=832)
    p.add_argument("--stride", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--tta", type=int, default=4, choices=(1, 4, 8))
    p.add_argument("--ms-tta", type=float, nargs="+", default=[0.88, 1.12])
    p.add_argument("--save-maps-dir", type=Path, default=None, help="Optional dir to save predicted .npz maps")
    p.add_argument("--out-csv", type=Path, default=REPO_ROOT / "outputs/submission_from_weights.csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert args.weights.exists(), f"Missing trained weights file: {args.weights}"
    img_dir = args.data_dir / "images"
    sample_csv = args.data_dir / "SampleSubmission.csv"

    print(f"Loading model arch={args.arch} (out_channels={args.out_channels}) on {device}...", flush=True)
    model = build_model(args.arch, out_channels=args.out_channels).to(device)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded trained checkpoint {args.weights.name}: missing={len(missing)} (frozen backbone base), unexpected={len(unexpected)}", flush=True)
    model.eval()

    ctx_rgb = build_rgb_context_index(img_dir, args.cv_csv if args.cv_csv.exists() else None, args.test_csv)
    test_rows = load_test_rows(args.test_csv)
    test_ms = build_mosaics(test_rows, img_dir, truth_by_id=None, connectivity=4)
    cp = json.loads(args.city_params.read_text())
    cp["freetown"].update(t_hi=0.60, t_lo=0.28, ridge_alpha=0.0)
    cp["dandora"].update(t_hi=0.45, t_lo=0.20, ridge_alpha=0.0)
    cp["khayamandi"].update(t_hi=0.52, t_lo=0.22, ridge_alpha=0.0)

    if args.save_maps_dir:
        args.save_maps_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    test_preds = {}
    for idx, m in enumerate(test_ms, 1):
        pm, pr = predict_multiscale(model, m, args.crop_size, args.stride, args.batch_size,
                                    args.tta, args.net_size, tuple(args.ms_tta), device, ctx_rgb)
        if args.save_maps_dir:
            np.savez_compressed(
                args.save_maps_dir / f"comp_{m['comp_id']:03d}.npz",
                mask=np.clip(np.rint(pm * 255.0), 0, 255).astype(np.uint8),
                ridge=np.clip(np.rint(pr * 255.0), 0, 255).astype(np.uint8),
            )
        mls = vectorize_city_mosaic(pm, pr, m, cp, max_bridge_m=20.0, snap_alpha=0.0)
        test_preds.update(clip_mosaic_to_tiles(mls, m["tiles"]))
        print(f"  [{idx:02d}/{len(test_ms)}] comp_{m['comp_id']:03d} ({m['city']}, {len(m['tiles'])} tiles) done ({time.monotonic()-t0:.1f}s)", flush=True)

    verify_and_write_submission(sample_csv, test_preds, args.out_csv, test_spatial_csv=args.test_csv)


if __name__ == "__main__":
    main()
