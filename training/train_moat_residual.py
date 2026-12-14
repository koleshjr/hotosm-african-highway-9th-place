"""Weapon #2: 14-Channel 1024x1024 (305m) Spatial-Moat GT + Dual-Prior (v10 + w17_5f) Residual Refiner.

Genuinely unconventional, 100%-legal architecture targeting ALL THREE metrics (1m F1 + APLS + TOPO):
  1. 14-channel 1024x1024 (4x4 tiles = 305m x 305m!) input:
       [RGB (3), v10_pm (1), v10_pr (1), v10_geom4 (4), w17_pm (1), w17_pr (1), |v10-w17| (1),
        known_train_gt_road (1), known_train_gt_mask (1)]
  2. True Residual Initialization on logit(v10_pm) & logit(v10_pr):
       Step 0 reproduces our 60-model 0.62251 LB v10 ensemble identically -> impossible to collapse!
       Learns strictly to: (a) resolve v10 vs w17_5f disagreements using 305m RGB, (b) bridge tree/shadow
       occlusions, and (c) transfer neighborhood HOTOSM mapper style, road-class threshold, & local +/-2px
       registration across the 1-tile moat from surrounding Train.csv GT roads!
  3. Zero-Leakage 1-Tile Moat Simulation:
       - Training (fit tiles only): 65% of crops punch out a tile-aligned 2x2..3x3 cutout + 1-tile moat
         (known_gt=0 inside cutout+moat, known_gt=fit GT outside moat; loss supervised ONLY inside cutout!),
         35% mask ALL known_gt (handles deep-interior Test tiles cleanly!).
       - Validation (val fold): known_gt populated ONLY from fit tiles at Chebyshev distance >= 2 from EVERY
         val tile (exact 1-to-1 simulation of Test.csv's 1-tile moat!).
       - Test inference: known_gt populated from ALL 7,246 Train.csv tiles!
  4. Cleanlab pixel noise masking (--cleanlab-masks) + razor-sharp 0.62m centerline + w_cldice=0.50 + w_geom=0.65!
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import timm

from eval_harness import evaluate_predictions
from losses import MosaicRoadLoss
from models import ConvGNAct, HighResUNetPPHead, ResBlock
from mosaics import (
    DIST_SCALE, FILL_RGB, TileMosaicStore,
    build_mosaics, build_rgb_context_index, load_split_rows, load_test_rows, load_truth,
)
from train_mosaic import _pack_geom4_i8
from train_stage2_topo import ModelEMA, _d4_geom4, _d4_spatial, _inv_d4_geom4, _inv_d4_spatial, _make_hann_2d
from vectorize import clip_mosaic_to_tiles, vectorize_mosaic_v2


def _logit_t(p):
    p = p.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(p / (1.0 - p))


class Weapon2MoatResidualUNetPP(nn.Module):
    """14-Channel ConvNeXtV2-Large + HighResUNetPPHead residual refiner anchored on logit(v10)."""

    def __init__(self, backbone_name="convnextv2_large.fcmae_ft_in22k_in1k_384", fpn_dim=256, out_channels=8):
        super().__init__()
        self.out_channels = out_channels
        self.backbone = timm.create_model(
            backbone_name, pretrained=True, features_only=True, in_chans=14,
        )
        for mod in self.backbone.modules():
            if isinstance(mod, nn.Conv2d) and mod.in_channels == 14:
                with torch.no_grad():
                    mod.weight[:, 3:].mul_(0.12)
                break

        chs = list(self.backbone.feature_info.channels()[-4:])
        self.decoder = HighResUNetPPHead(chs, dim=fpn_dim, out_channels=out_channels)
        self.decoder.x0_0 = nn.Sequential(ConvGNAct(14, 32, 3, 1, 1), ResBlock(32))

        # Zero-init final classification conv on mask & ridge channels so step 0 == exact 60-model v10!
        with torch.no_grad():
            self.decoder.head.weight[:2].zero_()
            if self.decoder.head.bias is not None:
                self.decoder.head.bias[:2].zero_()

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb_01, aux_11ch):
        # aux_11ch: [v10_pm(0), v10_pr(1), v10_g4(2:6), w17_pm(6), w17_pr(7), diff(8), known_gt(9), known_mask(10)]
        rgb_n = (rgb_01 - self.mean) / self.std
        a_norm = torch.cat([
            (aux_11ch[:, 0:2] - 0.5) * 2.0,
            aux_11ch[:, 2:6],
            (aux_11ch[:, 6:9] - 0.5) * 2.0,
            aux_11ch[:, 9:11],
        ], dim=1)
        x14 = torch.cat([rgb_n, a_norm], dim=1)
        feats = self.backbone(x14)[-4:]
        delta = self.decoder(x14, feats)
        base_m = _logit_t(aux_11ch[:, 0:1])
        base_r = _logit_t(aux_11ch[:, 1:2])
        out = torch.cat([
            base_m + delta[:, 0:1],
            base_r + delta[:, 1:2],
            delta[:, 2:],
        ], dim=1)
        return out


def build_global_prior_grid(cv_csv, test_csv, img_dir, truth, pack_root):
    """Index ALL 11,794 tiles' (source, gx, gy) -> 9-ch prior arrays (strictly OOF for train, 5f avg for test)."""
    pgrid = {}
    pack_root = Path(pack_root)
    for fold in range(5):
        vrows = load_split_rows(cv_csv, fold, "val")
        ms = build_mosaics(vrows, img_dir, truth_by_id=truth, connectivity=4)
        for m in ms:
            with np.load(pack_root / f"oof_f{fold}" / f"comp_{m['comp_id']:03d}.npz", allow_pickle=False) as z:
                v10_pm, v10_pr, v10_g4 = z["v10_pm"], z["v10_pr"], z["v10_g4"]
                w17_pm, w17_pr, diff = z["w17_pm"], z["w17_pr"], z["diff"]
            for t in m["tiles"]:
                ox, oy = t["ox"], t["oy"]
                pgrid[(m["source"], t["gx"], t["gy"])] = (
                    v10_pm[oy:oy + 256, ox:ox + 256].copy(),
                    v10_pr[oy:oy + 256, ox:ox + 256].copy(),
                    v10_g4[:, oy:oy + 256, ox:ox + 256].copy(),
                    w17_pm[oy:oy + 256, ox:ox + 256].copy(),
                    w17_pr[oy:oy + 256, ox:ox + 256].copy(),
                    diff[oy:oy + 256, ox:ox + 256].copy(),
                )
    if test_csv is not None and (pack_root / "test").exists():
        trows = load_test_rows(test_csv)
        tms = build_mosaics(trows, img_dir, truth_by_id=None, connectivity=4)
        for m in tms:
            with np.load(pack_root / "test" / f"comp_{m['comp_id']:03d}.npz", allow_pickle=False) as z:
                v10_pm, v10_pr, v10_g4 = z["v10_pm"], z["v10_pr"], z["v10_g4"]
                w17_pm, w17_pr, diff = z["w17_pm"], z["w17_pr"], z["diff"]
            for t in m["tiles"]:
                ox, oy = t["ox"], t["oy"]
                pgrid[(m["source"], t["gx"], t["gy"])] = (
                    v10_pm[oy:oy + 256, ox:ox + 256].copy(),
                    v10_pr[oy:oy + 256, ox:ox + 256].copy(),
                    v10_g4[:, oy:oy + 256, ox:ox + 256].copy(),
                    w17_pm[oy:oy + 256, ox:ox + 256].copy(),
                    w17_pr[oy:oy + 256, ox:ox + 256].copy(),
                    diff[oy:oy + 256, ox:ox + 256].copy(),
                )
    return pgrid


def _gt_ridge_from_dist_q(dist_q):
    dm = dist_q.astype(np.float32) * (1.0 / DIST_SCALE)
    r = np.exp(-0.5 * (dm / 0.60) ** 2)
    r[dm >= 4.0] = 0.0
    return r.astype(np.float32)


class Weapon2MoatDataset(Dataset):
    def __init__(self, store, pgrid, crop_size=1024, samples_per_epoch=2200, seed=42, context_rgb_index=None):
        self.store = store
        self.pgrid = pgrid
        self.crop_size = crop_size
        self.samples_per_epoch = samples_per_epoch
        self.base_seed = seed
        self.context_rgb_index = context_rgb_index
        self._ctx_cache = {}
        self.epoch = 0

        city_boost = {"freetown": 1.0, "dandora": 4.0, "khayamandi": 4.0}
        self.anchors, weights = [], []
        for t in store.tiles:
            cb = city_boost.get(t["city"], 1.0)
            pos_w = 0.65 if t["is_empty"] else 1.0
            self.anchors.append((t["source"], t["gx"], t["gy"]))
            weights.append(cb * pos_w)
        weights = np.asarray(weights, dtype=np.float64)
        self.probs = weights / weights.sum()

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.samples_per_epoch

    def _extract(self, source, px0, py0, size, cutout_tiles, moat_tiles, expose_gt):
        rgb = np.empty((size, size, 3), dtype=np.uint8); rgb[:, :] = FILL_RGB
        valid = np.zeros((size, size), dtype=bool)
        dist_q = np.full((size, size), 255, dtype=np.uint8)
        aux = np.zeros((11, size, size), dtype=np.float32)

        gx0, gx1 = px0 // 256, (px0 + size - 1) // 256
        gy0, gy1 = py0 // 256, (py0 + size - 1) // 256
        for gy in range(gy0, gy1 + 1):
            ty0 = gy * 256
            sy0, sy1 = max(py0, ty0), min(py0 + size, ty0 + 256)
            if sy1 <= sy0:
                continue
            dy0, dy1, ly0, ly1 = sy0 - py0, sy1 - py0, sy0 - ty0, sy1 - ty0
            for gx in range(gx0, gx1 + 1):
                tx0 = gx * 256
                sx0, sx1 = max(px0, tx0), min(px0 + size, tx0 + 256)
                if sx1 <= sx0:
                    continue
                dx0, dx1, lx0, lx1 = sx0 - px0, sx1 - px0, sx0 - tx0, sx1 - tx0
                k_tile = (source, gx, gy)
                entry = self.store.grid.get(k_tile)
                if entry is not None:
                    rgb[dy0:dy1, dx0:dx1] = entry["rgb"][ly0:ly1, lx0:lx1]
                    dist_q[dy0:dy1, dx0:dx1] = entry["dist_q"][ly0:ly1, lx0:lx1]
                    in_cut = (gx, gy) in cutout_tiles
                    in_moat = (gx, gy) in moat_tiles
                    if expose_gt and (not in_cut) and (not in_moat):
                        aux[9, dy0:dy1, dx0:dx1] = _gt_ridge_from_dist_q(entry["dist_q"][ly0:ly1, lx0:lx1])
                        aux[10, dy0:dy1, dx0:dx1] = 1.0
                    # Supervise ONLY on unknown cutout tiles (or all fit tiles when expose_gt=False)
                    if (not expose_gt) or in_cut:
                        vm = entry.get("valid_mask")
                        valid[dy0:dy1, dx0:dx1] = vm[ly0:ly1, lx0:lx1] if vm is not None else True
                elif self.context_rgb_index is not None:
                    ctx_arr = self._ctx_cache.get(k_tile)
                    if ctx_arr is None:
                        ctx_path = self.context_rgb_index.get(k_tile)
                        if ctx_path is not None:
                            with Image.open(ctx_path) as im:
                                ctx_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                            if len(self._ctx_cache) < 6000:
                                self._ctx_cache[k_tile] = ctx_arr
                    if ctx_arr is not None:
                        rgb[dy0:dy1, dx0:dx1] = ctx_arr[ly0:ly1, lx0:lx1]

                pr_pack = self.pgrid.get(k_tile)
                if pr_pack is not None:
                    v10_pm, v10_pr, v10_g4, w17_pm, w17_pr, diff = pr_pack
                    aux[0, dy0:dy1, dx0:dx1] = v10_pm[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                    aux[1, dy0:dy1, dx0:dx1] = v10_pr[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                    aux[2:6, dy0:dy1, dx0:dx1] = v10_g4[:, ly0:ly1, lx0:lx1] * (1.0 / 127.0)
                    aux[6, dy0:dy1, dx0:dx1] = w17_pm[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                    aux[7, dy0:dy1, dx0:dx1] = w17_pr[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                    aux[8, dy0:dy1, dx0:dx1] = diff[ly0:ly1, lx0:lx1] * (1.0 / 255.0)

        return rgb, valid, dist_q, aux

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100000 + idx)
        ai = int(rng.choice(len(self.anchors), p=self.probs))
        src, agx, agy = self.anchors[ai]
        cx, cy = agx * 256 + 128, agy * 256 + 128
        jitter = 192
        px0 = cx + int(rng.integers(-jitter, jitter + 1)) - self.crop_size // 2
        py0 = cy + int(rng.integers(-jitter, jitter + 1)) - self.crop_size // 2

        # 65% Spatial-Moat simulation (1-tile moat around 1x1..2x2 unknown cutout!); 35% interior (no known GT)
        expose_gt = bool(rng.random() < 0.65)
        cutout_tiles, moat_tiles = set(), set()
        if expose_gt:
            cw = int(rng.integers(1, 3))  # 1 or 2 tiles wide cutout so outer ring of 4x4 crop sees known Train GT!
            ch = int(rng.integers(1, 3))
            cx0 = agx - int(rng.integers(0, cw))
            cy0 = agy - int(rng.integers(0, ch))
            for gy in range(cy0, cy0 + ch):
                for gx in range(cx0, cx0 + cw):
                    cutout_tiles.add((gx, gy))
            for gy in range(cy0 - 1, cy0 + ch + 1):
                for gx in range(cx0 - 1, cx0 + cw + 1):
                    if (gx, gy) not in cutout_tiles:
                        moat_tiles.add((gx, gy))

        rgb, valid, dist_q, aux = self._extract(src, px0, py0, self.crop_size, cutout_tiles, moat_tiles, expose_gt)

        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        aux_t = torch.from_numpy(aux).float()
        val_t = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        dist_t = torch.from_numpy(dist_q.astype(np.float32)).unsqueeze(0).div_(DIST_SCALE)

        # Exact D4 dihedral augmentation
        k = int(rng.integers(0, 4))
        flip = bool(rng.integers(0, 2))
        img_t = _d4_spatial(img_t, k, flip)
        val_t = _d4_spatial(val_t, k, flip)
        dist_t = _d4_spatial(dist_t, k, flip)
        aux_g4 = _d4_geom4(aux_t[2:6], k, flip)
        aux_t = torch.cat([
            _d4_spatial(aux_t[0:2], k, flip),
            aux_g4,
            _d4_spatial(aux_t[6:11], k, flip),
        ], dim=0)

        # Mild RGB photometric jitter
        if rng.random() < 0.7:
            img_t = (img_t * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-0.04, 0.04))).clamp_(0.0, 1.0)

        # Mild occlusion dropout on Stage-1 priors (15% random holes in v10/w17 so RGB+moat learn to bridge!)
        if rng.random() < 0.30:
            H, W = self.crop_size, self.crop_size
            for _ in range(int(rng.integers(2, 6))):
                rh = int(rng.integers(32, 96)); rw = int(rng.integers(32, 96))
                ry = int(rng.integers(0, H - rh)); rx = int(rng.integers(0, W - rw))
                # Don't zero v10_pm/pr completely in residual base; gently damp them toward 0.05 in hole
                aux_t[0:2, ry:ry + rh, rx:rx + rw] *= 0.15
                aux_t[2:9, ry:ry + rh, rx:rx + rw] = 0.0

        return img_t, aux_t, dist_t, val_t


@torch.inference_mode()
def predict_mosaic_weapon2(model, mosaic, pgrid, known_gt_grid, win_size=1024, stride=512, batch_size=2, tta=4, context_rgb_index=None):
    """Seamless 1024x1024 D4-TTA inference with surrounding RGB, Stage-1 priors, and strictly moat-safe Train GT."""
    H, W = mosaic["H"], mosaic["W"]
    src, x0, y0 = mosaic["source"], mosaic["x0"], mosaic["y0"]
    pad = win_size // 2
    Hp, Wp = H + 2 * pad, W + 2 * pad

    # Build padded 14-channel canvas (RGB + 11 aux) spanning surrounding tiles cleanly!
    rgb_p = np.empty((Hp, Wp, 3), dtype=np.uint8); rgb_p[:, :] = FILL_RGB
    aux_p = np.zeros((11, Hp, Wp), dtype=np.float32)

    gx_min = x0 - (pad // 256 + 1)
    gx_max = x0 + mosaic["nx"] + (pad // 256 + 1)
    gy_min = y0 - (pad // 256 + 1)
    gy_max = y0 + mosaic["ny"] + (pad // 256 + 1)

    for gy in range(gy_min, gy_max + 1):
        ty0 = (gy - y0) * 256 + pad
        sy0, sy1 = max(0, ty0), min(Hp, ty0 + 256)
        if sy1 <= sy0:
            continue
        ly0, ly1 = sy0 - ty0, sy1 - ty0
        for gx in range(gx_min, gx_max + 1):
            tx0 = (gx - x0) * 256 + pad
            sx0, sx1 = max(0, tx0), min(Wp, tx0 + 256)
            if sx1 <= sx0:
                continue
            lx0, lx1 = sx0 - tx0, sx1 - tx0
            k_tile = (src, gx, gy)
            if context_rgb_index and k_tile in context_rgb_index:
                with Image.open(context_rgb_index[k_tile]) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                rgb_p[sy0:sy1, sx0:sx1] = arr[ly0:ly1, lx0:lx1]
            pr_pack = pgrid.get(k_tile)
            if pr_pack is not None:
                v10_pm, v10_pr, v10_g4, w17_pm, w17_pr, diff = pr_pack
                aux_p[0, sy0:sy1, sx0:sx1] = v10_pm[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                aux_p[1, sy0:sy1, sx0:sx1] = v10_pr[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                aux_p[2:6, sy0:sy1, sx0:sx1] = v10_g4[:, ly0:ly1, lx0:lx1] * (1.0 / 127.0)
                aux_p[6, sy0:sy1, sx0:sx1] = w17_pm[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                aux_p[7, sy0:sy1, sx0:sx1] = w17_pr[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
                aux_p[8, sy0:sy1, sx0:sx1] = diff[ly0:ly1, lx0:lx1] * (1.0 / 255.0)
            gt_dq = known_gt_grid.get(k_tile)
            if gt_dq is not None:
                aux_p[9, sy0:sy1, sx0:sx1] = _gt_ridge_from_dist_q(gt_dq[ly0:ly1, lx0:lx1])
                aux_p[10, sy0:sy1, sx0:sx1] = 1.0

    # Copy exact mosaic RGB over interior
    rgb_p[pad:pad + H, pad:pad + W] = np.where(mosaic["valid"][:, :, None], mosaic["rgb"], rgb_p[pad:pad + H, pad:pad + W])

    ys = list(range(pad - win_size // 4, pad + H - win_size + 1 + win_size // 4, stride))
    xs = list(range(pad - win_size // 4, pad + W - win_size + 1 + win_size // 4, stride))
    ys = sorted(set(max(0, min(Hp - win_size, y)) for y in ys + [pad, pad + H - win_size]))
    xs = sorted(set(max(0, min(Wp - win_size, x)) for x in xs + [pad, pad + W - win_size]))
    coords = [(y, x) for y in ys for x in xs]

    hann = _make_hann_2d(win_size)
    acc = np.zeros((6, Hp, Wp), dtype=np.float32)  # pm, pr, geom4
    wsum = np.zeros((Hp, Wp), dtype=np.float32)
    views = [(0, False), (1, False), (2, False), (3, False)][:tta]

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        ims = torch.stack([torch.from_numpy(rgb_p[y:y + win_size, x:x + win_size]).permute(2, 0, 1).float().div_(255.0) for y, x in chunk]).cuda(non_blocking=True)
        axs = torch.stack([torch.from_numpy(aux_p[:, y:y + win_size, x:x + win_size]).float() for y, x in chunk]).cuda(non_blocking=True)
        pred_sum = None
        for k, fl in views:
            iv = _d4_spatial(ims, k, fl)
            av = torch.cat([_d4_spatial(axs[:, 0:2], k, fl), _d4_geom4(axs[:, 2:6], k, fl), _d4_spatial(axs[:, 6:11], k, fl)], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(iv, av).float()
            pm_r = _inv_d4_spatial(out[:, 0:2].sigmoid(), k, fl)
            g4 = _inv_d4_geom4(torch.tanh(out[:, 3:7]), k, fl)
            cur = torch.cat([pm_r, g4], dim=1)
            pred_sum = cur if pred_sum is None else (pred_sum + cur)
        pred_np = (pred_sum / len(views)).cpu().numpy()
        for bi, (y, x) in enumerate(chunk):
            acc[:, y:y + win_size, x:x + win_size] += pred_np[bi] * hann[None]
            wsum[y:y + win_size, x:x + win_size] += hann

    wsum = np.maximum(wsum, 1e-6)
    pm = (acc[0] / wsum)[pad:pad + H, pad:pad + W].astype(np.float32)
    pr = (acc[1] / wsum)[pad:pad + H, pad:pad + W].astype(np.float32)
    g4 = (acc[2:6] / wsum[None])[:, pad:pad + H, pad:pad + W].astype(np.float32)
    return pm, pr, g4


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cv-csv", type=Path, required=True)
    p.add_argument("--test-csv", type=Path, required=True)
    p.add_argument("--pack-root", type=Path, required=True)
    p.add_argument("--cleanlab-masks", type=Path, default=None)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backbone", type=str, default="convnextv2_large.fcmae_ft_in22k_in1k_384")
    p.add_argument("--crop-size", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--samples-per-epoch", type=int, default=2200)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--backbone-lr", type=float, default=2.0e-5)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")

    truth = load_truth(args.data_dir / "Train.csv")
    img_dir = args.data_dir / "images"
    fit_rows = load_split_rows(args.cv_csv, args.fold, "fit")
    val_rows = load_split_rows(args.cv_csv, args.fold, "val")
    ctx_rgb = build_rgb_context_index([args.cv_csv, args.test_csv], img_dir)
    city_prealign = {"dandora": (-0.8, 0.5), "khayamandi": (-0.5, -3.5)}

    cleanlab_masks = None
    if args.cleanlab_masks and args.cleanlab_masks.exists():
        with np.load(args.cleanlab_masks, allow_pickle=False) as cz:
            cleanlab_masks = {k: cz[k].astype(bool) for k in cz.files}
        print(f"Loaded {len(cleanlab_masks)} Cleanlab masks", flush=True)

    fit_store = TileMosaicStore(fit_rows, img_dir, truth_by_id=truth, workers=args.workers,
                                city_prealign=city_prealign, context_rgb_index=ctx_rgb, cleanlab_masks=cleanlab_masks)
    val_mosaics = build_mosaics(val_rows, img_dir, truth_by_id=truth, connectivity=4)
    pgrid = build_global_prior_grid(args.cv_csv, args.test_csv, img_dir, truth, args.pack_root)
    print(f"Weapon #2 ready: {len(fit_store.tiles)} fit tiles, {len(val_mosaics)} val mosaics, {len(pgrid)} prior tiles", flush=True)

    # Zero-leakage val known_gt_grid: ONLY fit tiles at Chebyshev distance >= 2 from EVERY val tile (exact 1-tile moat!)
    val_coords = {(r["source"], int(r["x19"]), int(r["y19"])) for r in val_rows}
    val_banned = set()
    for s, vx, vy in val_coords:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                val_banned.add((s, vx + dx, vy + dy))
    val_known_gt = {k: e["dist_q"] for k, e in fit_store.grid.items() if k not in val_banned}
    print(f"Val moat-safe known GT tiles: {len(val_known_gt)}/{len(fit_store.grid)} (strictly dist >= 2 tiles from val!)", flush=True)

    model = Weapon2MoatResidualUNetPP(args.backbone, fpn_dim=256, out_channels=8).cuda()
    ema = ModelEMA(model, decay=0.992)
    criterion = MosaicRoadLoss(
        band_half_m=0.62, ridge_sigma_m=0.40, corridor_half_m=2.25,
        w_mask=1.0, w_cldice=0.50, w_ridge=0.80, w_corridor=0.35,
        tversky_beta=0.52, ohem_frac=0.25, ohem_boost=2.5, w_geom=0.65,
        align_shift_px=0, ignore_outer_m=0.0,
    ).cuda()

    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.backbone_lr, "weight_decay": 0.03},
        {"params": hd_params, "lr": args.lr, "weight_decay": 0.01},
    ])

    ds = Weapon2MoatDataset(fit_store, pgrid, crop_size=args.crop_size, samples_per_epoch=args.samples_per_epoch,
                            seed=42 + args.fold * 17, context_rgb_index=ctx_rgb)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    total_steps = args.epochs * (len(loader) // args.grad_accum)
    step = 0
    best_comp, best_ep = -1.0, 0

    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss_sum = n_b = 0.0
        for bi, (ims, auxs, dists, vals) in enumerate(loader, 1):
            ims = ims.cuda(non_blocking=True); auxs = auxs.cuda(non_blocking=True)
            dists = dists.cuda(non_blocking=True); vals = vals.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ims, auxs)
                loss, _ = criterion(logits.float(), dists, vals, align_active=False)
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach()); n_b += 1
            if bi % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                step += 1
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total_steps))))
                if step < 30:
                    lr_scale = step / 30.0
                opt.param_groups[0]["lr"] = args.backbone_lr * lr_scale
                opt.param_groups[1]["lr"] = args.lr * lr_scale
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)

        # Evaluate EMA on Val (strict 1m + moat-safe known_gt!)
        ema.ema.eval()
        pred_val = {}
        for m in val_mosaics:
            pm, pr, g4 = predict_mosaic_weapon2(ema.ema, m, pgrid, val_known_gt, win_size=args.crop_size, stride=512,
                                                batch_size=4, tta=1, context_rgb_index=ctx_rgb)
            geom = vectorize_mosaic_v2(pm, pr, m["valid"], m["mpp"], ridge_alpha=0.0, t_hi=0.60, t_lo=0.28,
                                       max_t_bridge_m=20.0, geom4=g4, snap_alpha=0.35)
            pred_val.update(clip_mosaic_to_tiles(geom, m["tiles"]))
        res = evaluate_predictions(val_rows, truth, pred_val, workers=8)["overall"]
        comp = res["composite"]
        if comp > best_comp:
            best_comp, best_ep = comp, ep
            torch.save(ema.ema.state_dict(), args.out_dir / "best.pt")
        print(f"[W2 Ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,n_b):.4f} ({time.monotonic()-t0:.1f}s) | "
              f"VAL 1m F1={res['f1']:.5f} (P={res['precision']:.4f} R={res['recall']:.4f}) APLS={res['apls']:.5f} TOPO={res['topo']:.5f} COMP={comp:.5f} [best={best_comp:.5f}@ep{best_ep}]", flush=True)

    # Final 4-TTA Val + Test maps!
    ema.ema.load_state_dict(torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=True))
    ema.ema.cuda().eval()
    val_dir = args.out_dir / "val_maps"; val_dir.mkdir(exist_ok=True)
    pred_val = {}
    for m in val_mosaics:
        pm, pr, g4 = predict_mosaic_weapon2(ema.ema, m, pgrid, val_known_gt, win_size=args.crop_size, stride=512,
                                            batch_size=4, tta=4, context_rgb_index=ctx_rgb)
        np.savez_compressed(val_dir / f"comp_{m['comp_id']:03d}.npz",
                            mask=np.clip(np.rint(pm * 255), 0, 255).astype(np.uint8),
                            ridge=np.clip(np.rint(pr * 255), 0, 255).astype(np.uint8),
                            geom4=_pack_geom4_i8(g4, pm))
        geom = vectorize_mosaic_v2(pm, pr, m["valid"], m["mpp"], ridge_alpha=0.0, t_hi=0.60, t_lo=0.28,
                                   max_t_bridge_m=20.0, geom4=g4, snap_alpha=0.35)
        pred_val.update(clip_mosaic_to_tiles(geom, m["tiles"]))
    fres = evaluate_predictions(val_rows, truth, pred_val, workers=8)
    print("FINAL 4-TTA VAL:", json.dumps(fres["overall"], indent=2), flush=True)
    (args.out_dir / "final_summary.json").write_text(json.dumps({"best_epoch": best_ep, "overall": fres["overall"]}, indent=2) + "\n")

    # Test inference using ALL 7,246 Train.csv tiles as known GT across the 1-tile moat!
    all_train_rows = []
    for f in range(5):
        all_train_rows.extend(load_split_rows(args.cv_csv, f, "val"))
    all_tr_store = TileMosaicStore(all_train_rows, img_dir, truth_by_id=truth, workers=args.workers,
                                   city_prealign=city_prealign, context_rgb_index=None)
    test_known_gt = {k: e["dist_q"] for k, e in all_tr_store.grid.items()}
    test_rows = load_test_rows(args.test_csv)
    test_mosaics = build_mosaics(test_rows, img_dir, truth_by_id=None, connectivity=4)
    test_dir = args.out_dir / "test_maps"; test_dir.mkdir(exist_ok=True)
    t_ts = time.monotonic()
    for m in test_mosaics:
        pm, pr, g4 = predict_mosaic_weapon2(ema.ema, m, pgrid, test_known_gt, win_size=args.crop_size, stride=512,
                                            batch_size=4, tta=4, context_rgb_index=ctx_rgb)
        np.savez_compressed(test_dir / f"comp_{m['comp_id']:03d}.npz",
                            mask=np.clip(np.rint(pm * 255), 0, 255).astype(np.uint8),
                            ridge=np.clip(np.rint(pr * 255), 0, 255).astype(np.uint8),
                            geom4=_pack_geom4_i8(g4, pm))
    print(f"Saved {len(test_mosaics)} Weapon #2 test maps in {time.monotonic()-t_ts:.1f}s", flush=True)
    (args.out_dir / ".DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
