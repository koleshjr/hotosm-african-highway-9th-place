"""Full-Mosaic Road Centerline Training, Sliding-Window Inference, Global Vectorization & Evaluation.

Features:
- Lossless stitched city mosaics (strictly fit-only for train, val-only for val, test-only for test).
- Continuous random crops (e.g., 768x768 = 3x3 tiles = 225m x 225m FOV!) anywhere inside mosaics.
- City-balanced sampling (boosts Dandora & Khayamandi to match/exceed test share).
- Rich geometric + photometric augmentations (D4 + scale jitter + color/gamma + CoarseDropout).
- Model EMA for smoother, sharper probabilities.
- Overlapping sliding-window inference with 2D Hann window blending + D4 TTA (4 or 8 views).
- Global mosaic vectorization (hysteresis + global thinning + spur pruning + gap bridging + exact [0,256] clip).
- Automatic threshold/vectorization sweep on val & full 3-metric scoring (F1, APLS, TOPO, Composite).
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_harness import evaluate_predictions
from losses import MosaicRoadLoss
from models import build_model, build_param_groups
from mosaics import (
    DIST_SCALE,
    FILL_RGB,
    TileMosaicStore,
    build_mosaics,
    build_rgb_context_index,
    load_split_rows,
    load_test_rows,
    load_truth,
)
from PIL import Image
from vectorize import clip_mosaic_to_tiles, vectorize_mosaic, vectorize_mosaic_v2


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _hann2d(size):
    w1 = np.hanning(size + 2)[1:-1].astype(np.float32)
    w2 = np.outer(w1, w1)
    return np.maximum(w2, 1e-3).astype(np.float32)


class MosaicCropDataset(Dataset):
    """Samples random continuous (crop_size x crop_size) windows from a lean TileMosaicStore.

    Supports:
    - Continuous 0-360° arbitrary-angle rotation (zero corner padding artifacts via oversized fetch!)
    - Scale jitter (0.85x-1.15x)
    - City-balanced sampling (4x Dandora & Khayamandi)
    - Optional SpaceNet-3 1300x1300 mosaic co-training (--spacenet-dir)
    """

    def __init__(self, store: TileMosaicStore, crop_size=768, samples_per_epoch=2400,
                 scale_jitter=(0.82, 1.20), rot_aug=True, augment=True, seed=42,
                 spacenet_files=None, spacenet_ratio=0.0, city_boost_small=2.5,
                 soft_pseudo_files=None, soft_pseudo_ratio=0.0):
        self.store = store
        self.crop_size = crop_size
        self.samples_per_epoch = samples_per_epoch
        self.scale_jitter = scale_jitter
        self.rot_aug = rot_aug
        self.augment = augment
        self.epoch = 0
        self.base_seed = seed
        self.spacenet_files = list(spacenet_files) if spacenet_files else []
        self.spacenet_ratio = float(spacenet_ratio) if self.spacenet_files else 0.0
        self.soft_pseudo_files = list(soft_pseudo_files) if soft_pseudo_files else []
        self.soft_pseudo_ratio = float(soft_pseudo_ratio) if self.soft_pseudo_files else 0.0
        self.soft_pseudo_probs = None
        if self.soft_pseudo_files:
            sp_w = []
            for p in self.soft_pseudo_files:
                with np.load(p, allow_pickle=False) as z:
                    n_val = float(z["valid"].sum()) / (256.0 * 256.0)
                    city = str(z["city"]) if "city" in z else "freetown"
                boost = float(city_boost_small) if city in ("dandora", "khayamandi") else 1.0
                sp_w.append(max(0.2, n_val) * boost)
            sp_w = np.asarray(sp_w, dtype=np.float64)
            self.soft_pseudo_probs = sp_w / sp_w.sum()

        # City-balanced sampling: boost Dandora & Khayamandi to match/exceed test share
        self.anchors = []
        weights = []
        city_boost = {"freetown": 1.0, "dandora": float(city_boost_small), "khayamandi": float(city_boost_small)}
        for t in store.tiles:
            cb = city_boost.get(t["city"], 1.0)
            pos_w = 0.65 if t["is_empty"] else 1.0
            self.anchors.append((t["source"], t["gx"] * 256 + 128, t["gy"] * 256 + 128))
            weights.append(cb * pos_w)
        weights = np.asarray(weights, dtype=np.float64)
        self.probs = weights / weights.sum()

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.samples_per_epoch

    def _sample_spacenet(self, rng, src_size):
        path = self.spacenet_files[int(rng.integers(0, len(self.spacenet_files)))]
        with np.load(path, allow_pickle=False) as z:
            rgb_full = z["rgb"]
            val_full = z["valid"]
            dq_full = z["dist_q"]
        H, W = val_full.shape
        if H >= src_size and W >= src_size:
            y0 = int(rng.integers(0, H - src_size + 1))
            x0 = int(rng.integers(0, W - src_size + 1))
            return rgb_full[y0:y0 + src_size, x0:x0 + src_size].copy(), val_full[y0:y0 + src_size, x0:x0 + src_size].copy(), dq_full[y0:y0 + src_size, x0:x0 + src_size].copy()
        # Pad if src_size > scene size
        rgb = np.empty((src_size, src_size, 3), dtype=np.uint8); rgb[:, :] = FILL_RGB
        val = np.zeros((src_size, src_size), dtype=bool)
        dq = np.full((src_size, src_size), 255, dtype=np.uint8)
        y0 = max(0, (src_size - H) // 2); x0 = max(0, (src_size - W) // 2)
        sy0 = max(0, (H - src_size) // 2); sx0 = max(0, (W - src_size) // 2)
        ch = min(H, src_size); cw = min(W, src_size)
        rgb[y0:y0 + ch, x0:x0 + cw] = rgb_full[sy0:sy0 + ch, sx0:sx0 + cw]
        val[y0:y0 + ch, x0:x0 + cw] = val_full[sy0:sy0 + ch, sx0:sx0 + cw]
        dq[y0:y0 + ch, x0:x0 + cw] = dq_full[sy0:sy0 + ch, sx0:sx0 + cw]
        return rgb, val, dq

    def _sample_soft_pseudo(self, rng, src_size):
        idx = int(rng.choice(len(self.soft_pseudo_files), p=self.soft_pseudo_probs))
        path = self.soft_pseudo_files[idx]
        with np.load(path, allow_pickle=False) as z:
            rgb_full = z["rgb"]
            val_full = z["valid"]
            pm_full = z["pm"]
            pr_full = z["pr"]
        H, W = val_full.shape
        # Pick a valid pixel anchor so crops always land on real test tiles (not empty bounding-box ocean)
        ys, xs = np.nonzero(val_full)
        if len(ys) > 0:
            pick = int(rng.integers(0, len(ys)))
            cy, cx = int(ys[pick]), int(xs[pick])
        else:
            cy, cx = H // 2, W // 2
        y0 = cy - src_size // 2
        x0 = cx - src_size // 2
        rgb = np.empty((src_size, src_size, 3), dtype=np.uint8); rgb[:, :] = FILL_RGB
        val = np.zeros((src_size, src_size), dtype=bool)
        pm = np.zeros((src_size, src_size), dtype=np.uint8)
        pr = np.zeros((src_size, src_size), dtype=np.uint8)
        sy0 = max(0, y0); sy1 = min(H, y0 + src_size)
        sx0 = max(0, x0); sx1 = min(W, x0 + src_size)
        if sy1 > sy0 and sx1 > sx0:
            dy0, dy1 = sy0 - y0, sy1 - y0
            dx0, dx1 = sx0 - x0, sx1 - x0
            rgb[dy0:dy1, dx0:dx1] = rgb_full[sy0:sy1, sx0:sx1]
            val[dy0:dy1, dx0:dx1] = val_full[sy0:sy1, sx0:sx1]
            pm[dy0:dy1, dx0:dx1] = pm_full[sy0:sy1, sx0:sx1]
            pr[dy0:dy1, dx0:dx1] = pr_full[sy0:sy1, sx0:sx1]
        return rgb, val, pm, pr

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100000 + idx)

        if self.augment and self.scale_jitter is not None and rng.random() < 0.50:
            sc = float(rng.uniform(self.scale_jitter[0], self.scale_jitter[1]))
            src_size = max(128, int(round(self.crop_size / sc)))
        else:
            src_size = self.crop_size

        use_rot = self.augment and self.rot_aug and (rng.random() < 0.75)
        fetch_size = int(math.ceil(src_size * 1.42)) if use_rot else src_size

        u_src = rng.random()
        is_soft = False
        has_rgb = None
        if self.soft_pseudo_ratio > 0 and u_src < self.soft_pseudo_ratio:
            is_soft = True
            rgb, valid, pm_u8, pr_u8 = self._sample_soft_pseudo(rng, fetch_size)
            dist_q = np.full((fetch_size, fetch_size), 255, dtype=np.uint8)
            has_rgb = valid
        elif self.spacenet_ratio > 0 and u_src < (self.soft_pseudo_ratio + self.spacenet_ratio):
            rgb, valid, dist_q = self._sample_spacenet(rng, fetch_size)
            pm_u8 = pr_u8 = None
            has_rgb = valid
        else:
            ai = int(rng.choice(len(self.anchors), p=self.probs))
            src, cx, cy = self.anchors[ai]
            jitter = src_size // 3
            jx = int(rng.integers(-jitter, jitter + 1))
            jy = int(rng.integers(-jitter, jitter + 1))
            px0 = cx + jx - fetch_size // 2
            py0 = cy + jy - fetch_size // 2
            rgb, valid, dist_q, has_rgb = self.store.extract_crop(src, px0, py0, fetch_size, return_has_rgb=True)
            pm_u8 = pr_u8 = None

        if use_rot:
            angle = float(rng.uniform(0.0, 360.0))
            ctr = (fetch_size * 0.5, fetch_size * 0.5)
            M = cv2.getRotationMatrix2D(ctr, angle, 1.0)
            rgb = cv2.warpAffine(rgb, M, (fetch_size, fetch_size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(int(c) for c in FILL_RGB))
            valid = cv2.warpAffine(valid.astype(np.uint8), M, (fetch_size, fetch_size), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            has_rgb = cv2.warpAffine(has_rgb.astype(np.uint8), M, (fetch_size, fetch_size), flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            m0 = (fetch_size - src_size) // 2
            rgb = rgb[m0:m0 + src_size, m0:m0 + src_size]
            valid = valid[m0:m0 + src_size, m0:m0 + src_size]
            has_rgb = has_rgb[m0:m0 + src_size, m0:m0 + src_size]
            if is_soft:
                pm_u8 = cv2.warpAffine(pm_u8, M, (fetch_size, fetch_size), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)[m0:m0 + src_size, m0:m0 + src_size]
                pr_u8 = cv2.warpAffine(pr_u8, M, (fetch_size, fetch_size), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)[m0:m0 + src_size, m0:m0 + src_size]
                dist_q = dist_q[m0:m0 + src_size, m0:m0 + src_size]
            else:
                dist_q = cv2.warpAffine(dist_q, M, (fetch_size, fetch_size), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=255)[m0:m0 + src_size, m0:m0 + src_size]

        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        val_t = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        has_rgb_t = torch.from_numpy(has_rgb.astype(np.float32)).unsqueeze(0)
        dist_t = torch.from_numpy(dist_q.astype(np.float32)).unsqueeze(0).div_(DIST_SCALE)
        if is_soft:
            soft_t = torch.stack([
                torch.from_numpy(pm_u8.astype(np.float32)).div_(255.0),
                torch.from_numpy(pr_u8.astype(np.float32)).div_(255.0),
            ], dim=0)
        else:
            soft_t = torch.zeros((2, src_size, src_size), dtype=torch.float32)

        if src_size != self.crop_size:
            img_t = F.interpolate(img_t.unsqueeze(0), size=(self.crop_size, self.crop_size),
                                  mode="bilinear", align_corners=False).squeeze(0)
            val_t = F.interpolate(val_t.unsqueeze(0), size=(self.crop_size, self.crop_size),
                                  mode="nearest").squeeze(0)
            has_rgb_t = F.interpolate(has_rgb_t.unsqueeze(0), size=(self.crop_size, self.crop_size),
                                      mode="nearest").squeeze(0)
            dist_t = F.interpolate(dist_t.unsqueeze(0), size=(self.crop_size, self.crop_size),
                                   mode="bilinear", align_corners=False).squeeze(0)
            soft_t = F.interpolate(soft_t.unsqueeze(0), size=(self.crop_size, self.crop_size),
                                   mode="bilinear", align_corners=False).squeeze(0)

        if self.augment:
            k = int(rng.integers(0, 4))
            if k:
                img_t = torch.rot90(img_t, k, (-2, -1))
                val_t = torch.rot90(val_t, k, (-2, -1))
                has_rgb_t = torch.rot90(has_rgb_t, k, (-2, -1))
                dist_t = torch.rot90(dist_t, k, (-2, -1))
                soft_t = torch.rot90(soft_t, k, (-2, -1))
            if rng.random() < 0.5:
                img_t = img_t.flip(-1)
                val_t = val_t.flip(-1)
                has_rgb_t = has_rgb_t.flip(-1)
                dist_t = dist_t.flip(-1)
                soft_t = soft_t.flip(-1)

            if rng.random() < 0.8:
                alpha = float(rng.uniform(0.85, 1.15))
                beta = float(rng.uniform(-0.08, 0.08))
                img_t = (img_t * alpha + beta).clamp_(0.0, 1.0)
            if rng.random() < 0.5:
                gamma = float(rng.uniform(0.85, 1.18))
                img_t = img_t.clamp_min(1e-5).pow(gamma)
            if rng.random() < 0.5:
                tint = torch.tensor(rng.uniform(0.92, 1.08, size=(3, 1, 1)), dtype=torch.float32)
                img_t = (img_t * tint).clamp_(0.0, 1.0)

            if rng.random() < 0.35:
                n_holes = int(rng.integers(1, 5))
                fill_c = torch.tensor(FILL_RGB / 255.0, dtype=torch.float32).view(3, 1, 1)
                for _ in range(n_holes):
                    hs = int(rng.integers(16, 44))
                    ws = int(rng.integers(16, 44))
                    hy = int(rng.integers(0, self.crop_size - hs))
                    hx = int(rng.integers(0, self.crop_size - ws))
                    if rng.random() < 0.5:
                        tint_val = torch.tensor(rng.uniform(0.15, 0.35, size=(3, 1, 1)), dtype=torch.float32)
                    else:
                        tint_val = fill_c
                    img_t[:, hy:hy + hs, hx:hx + ws] = tint_val

            fill_c = torch.tensor(FILL_RGB / 255.0, dtype=torch.float32).view(3, 1, 1)
            img_t = torch.where(has_rgb_t > 0.5, img_t, fill_c)

        return img_t, dist_t, val_t, torch.tensor(1.0 if is_soft else 0.0, dtype=torch.float32), soft_t


def _invert_geom_d4(geom4, k, flip):
    """Exact D4 inverse transform for 4 geometric channels [sin2t, cos2t, dx, dy].

    Matches forward augmentation: x_in = rot90(flip(x, -1) if flip else x, k, (-2, -1)).
    """
    g = torch.rot90(geom4, -k, (-2, -1)) if k else geom4
    s2, c2, dx, dy = g[:, 0:1], g[:, 1:2], g[:, 2:3], g[:, 3:4]
    if k == 1:
        s2, c2 = -s2, -c2
        dx, dy = -dy, dx
    elif k == 2:
        dx, dy = -dx, -dy
    elif k == 3:
        s2, c2 = -s2, -c2
        dx, dy = dy, -dx
    g = torch.cat([s2, c2, dx, dy], dim=1)
    if flip:
        g = g.flip(-1)
        s2, c2, dx, dy = -g[:, 0:1], g[:, 1:2], -g[:, 2:3], g[:, 3:4]
        g = torch.cat([s2, c2, dx, dy], dim=1)
    return g


def _extract_conn3_d4(logits_all, k, flip):
    """Extract 3-channel D4-invariant CoANet connectivity summary from 24/32-ch logits and invert (k, flip).

    Channels:
      0: r=3 (0.9m) max_d p(d)                 -- crisp local road + junction/endpoint connectivity
      1: r=9 (2.7m) max_{d<4} sqrt(p(d)*p(d+4)) -- through-road shadow/gap continuity
      2: r=21 (6.3m) max_{d<4} sqrt(p(d)*p(d+4)) -- canopy-spanning bridge (0 if <32 ch)
    """
    c_r3 = logits_all[:, 8:16].sigmoid().amax(dim=1, keepdim=True)
    p9 = logits_all[:, 16:24].sigmoid()
    c_r9 = torch.sqrt((p9[:, :4] * p9[:, 4:8]).clamp_min(1e-8)).amax(dim=1, keepdim=True)
    if logits_all.shape[1] >= 32:
        p21 = logits_all[:, 24:32].sigmoid()
        c_r21 = torch.sqrt((p21[:, :4] * p21[:, 4:8]).clamp_min(1e-8)).amax(dim=1, keepdim=True)
    else:
        c_r21 = torch.zeros_like(c_r9)
    c3 = torch.cat([c_r3, c_r9, c_r21], dim=1)
    if k:
        c3 = torch.rot90(c3, -k, (-2, -1))
    if flip:
        c3 = c3.flip(-1)
    return c3


def _pack_geom4_i8(g4, pm, pm_thr=0.025, dilate_px=25):
    """Compress geom4 into int8 while zeroing far-background noise (>7m from any road) for 6-8x smaller .npz archives."""
    g_i8 = np.clip(np.rint(g4 * 127.0), -127, 127).astype(np.int8)
    road_u8 = (pm >= pm_thr).astype(np.uint8)
    if dilate_px > 0 and road_u8.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        keep = cv2.dilate(road_u8, k) > 0
    else:
        keep = road_u8 > 0
    g_i8[:, ~keep] = 0
    return g_i8


@torch.inference_mode()
def predict_mosaic_sliding(model, mosaic, win_size=768, stride=384, batch_size=8, tta=4, input_scale=1.0, net_size=0, device="cuda", return_geom=False, return_conn=False, context_rgb_index=None):
    """Overlapping sliding-window inference with 2D Hann blending + D4 TTA over full mosaic.

    Supports input_scale > 1.0 (e.g. 1.5x: upsamples win_size native crop to round(win_size*1.5)
    for 2.25x denser ViT/CNN tokens per square meter, then downsamples logits back to win_size!),
    or explicit net_size override (e.g. 784 for patch-14 DINOv2/EVA02, 1024 for SAM2-Hiera).
    When context_rgb_index is provided, fills surrounding pad & concavities with real adjacent
    competition RGB (pure imagery only, zero labels; output HxW and val_pad are unchanged).
    """
    model.eval()
    H, W = mosaic["H"], mosaic["W"]
    rgb = mosaic["rgb"]
    valid = mosaic["valid"]

    pad_t = win_size // 4
    pad_l = win_size // 4
    pad_b = max(win_size // 4, win_size - H)
    pad_r = max(win_size // 4, win_size - W)

    pH = H + pad_t + pad_b
    pW = W + pad_l + pad_r
    canvas = np.empty((pH, pW, 3), dtype=np.uint8)
    canvas[:, :] = FILL_RGB
    canvas[pad_t:pad_t + H, pad_l:pad_l + W] = rgb

    val_pad = np.zeros((pH, pW), dtype=bool)
    val_pad[pad_t:pad_t + H, pad_l:pad_l + W] = valid

    if context_rgb_index:
        src = mosaic["source"]
        px0_global = mosaic["x0"] * 256 - pad_l
        py0_global = mosaic["y0"] * 256 - pad_t
        gx0 = px0_global // 256
        gx1 = (px0_global + pW - 1) // 256
        gy0 = py0_global // 256
        gy1 = (py0_global + pH - 1) // 256
        for gy in range(gy0, gy1 + 1):
            ty0 = gy * 256
            sy0 = max(py0_global, ty0)
            sy1 = min(py0_global + pH, ty0 + 256)
            if sy1 <= sy0:
                continue
            dy0, dy1 = sy0 - py0_global, sy1 - py0_global
            ly0, ly1 = sy0 - ty0, sy1 - ty0
            for gx in range(gx0, gx1 + 1):
                p = context_rgb_index.get((src, gx, gy))
                if p is None:
                    continue
                tx0 = gx * 256
                sx0 = max(px0_global, tx0)
                sx1 = min(px0_global + pW, tx0 + 256)
                if sx1 <= sx0:
                    continue
                dx0, dx1 = sx0 - px0_global, sx1 - px0_global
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

    coords = []
    for y in ys:
        for x in xs:
            if val_pad[y:y + win_size, x:x + win_size].any():
                coords.append((y, x))

    n_ch = 2 + (4 if return_geom else 0) + (3 if return_conn else 0)
    acc = np.zeros((n_ch, pH, pW), dtype=np.float32)
    wsum = np.zeros((pH, pW), dtype=np.float32)
    hann = _hann2d(win_size)
    net_size = int(net_size) if net_size and net_size > 0 else int(round(win_size * input_scale / 32.0)) * 32

    if tta == 1:
        views = [(0, False)]
    elif tta == 4:
        views = [(0, False), (1, False), (2, False), (3, False)]
    else:
        views = [(k, f) for f in (False, True) for k in range(4)]

    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        imgs = np.stack([canvas[y:y + win_size, x:x + win_size] for y, x in chunk], axis=0)
        batch = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(255.0)
        if net_size != win_size:
            batch_in = F.interpolate(batch, size=(net_size, net_size), mode="bilinear", align_corners=False)
        else:
            batch_in = batch

        pred_sum = torch.zeros((len(chunk), n_ch, win_size, win_size), device=device, dtype=torch.float32)
        for k, flip in views:
            x_in = batch_in.flip(-1) if flip else batch_in
            if k:
                x_in = torch.rot90(x_in, k, (-2, -1))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_all = model(x_in)
            if net_size != win_size:
                logits_all = F.interpolate(logits_all.float(), size=(win_size, win_size), mode="bilinear", align_corners=False)
            else:
                logits_all = logits_all.float()
            probs = logits_all[:, :2].sigmoid()
            if k:
                probs = torch.rot90(probs, -k, (-2, -1))
            if flip:
                probs = probs.flip(-1)
            parts = [probs]
            if return_geom:
                if logits_all.shape[1] >= 7:
                    parts.append(_invert_geom_d4(torch.tanh(logits_all[:, 3:7]), k, flip))
                else:
                    parts.append(torch.zeros((len(chunk), 4, win_size, win_size), device=device, dtype=torch.float32))
            if return_conn:
                if logits_all.shape[1] >= 24:
                    parts.append(_extract_conn3_d4(logits_all, k, flip))
                else:
                    parts.append(torch.zeros((len(chunk), 3, win_size, win_size), device=device, dtype=torch.float32))
            pred_sum += torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        pred_np = (pred_sum / len(views)).cpu().numpy()

        for bi, (y, x) in enumerate(chunk):
            for ci in range(n_ch):
                acc[ci, y:y + win_size, x:x + win_size] += pred_np[bi, ci] * hann
            wsum[y:y + win_size, x:x + win_size] += hann

    wsum = np.maximum(wsum, 1e-6)
    pm = (acc[0] / wsum)[pad_t:pad_t + H, pad_l:pad_l + W].astype(np.float32)
    pr = (acc[1] / wsum)[pad_t:pad_t + H, pad_l:pad_l + W].astype(np.float32)
    out = [pm, pr]
    ci_off = 2
    if return_geom:
        g4 = (acc[ci_off:ci_off + 4] / wsum[None])[..., pad_t:pad_t + H, pad_l:pad_l + W].astype(np.float32)
        out.append(g4)
        ci_off += 4
    if return_conn:
        c3 = (acc[ci_off:ci_off + 3] / wsum[None])[..., pad_t:pad_t + H, pad_l:pad_l + W].astype(np.float32)
        out.append(c3)
    return tuple(out)


@torch.inference_mode()
def predict_mosaic_multiscale(model, mosaic, win_size=768, stride=384, batch_size=8, tta=4, input_scale=1.0, net_size=0, ms_scales=(1.0,), device="cuda", return_geom=False, return_conn=False, context_rgb_index=None):
    """Multi-scale D4-TTA sliding-window inference (averages across native crop scale multipliers into fixed net_size)."""
    if not ms_scales or (len(ms_scales) == 1 and abs(ms_scales[0] - 1.0) < 1e-4):
        return predict_mosaic_sliding(model, mosaic, win_size=win_size, stride=stride,
                                      batch_size=batch_size, tta=tta, input_scale=input_scale,
                                      net_size=net_size, device=device, return_geom=return_geom,
                                      return_conn=return_conn, context_rgb_index=context_rgb_index)
    accs = None
    for sc in ms_scales:
        ws = max(256, int(round(win_size * sc / 32.0)) * 32)
        st = max(128, int(round(stride * sc / 32.0)) * 32)
        res = predict_mosaic_sliding(model, mosaic, win_size=ws, stride=st,
                                     batch_size=batch_size, tta=tta, input_scale=input_scale,
                                     net_size=net_size, device=device, return_geom=return_geom,
                                     return_conn=return_conn, context_rgb_index=context_rgb_index)
        if accs is None:
            accs = [arr / len(ms_scales) for arr in res]
        else:
            for i, arr in enumerate(res):
                accs[i] += arr / len(ms_scales)
    return tuple(a.astype(np.float32) for a in accs)


def _soft_distill_loss(logits, soft_t, valid):
    """Exact unbiased continuous Soft-BCE + Soft-Dice + Soft-Ridge + Soft-clDice distillation over ALL valid pixels!

    NOTE: Do NOT supervise CoANet-32ch directional connectivity with cubed soft probabilities (pm*mid*end),
    which suppresses r=21 long-range canopy bridges to 0%. Let CoANet-32ch train strictly on crisp GT tiles!
    """
    denom = valid.sum().clamp_min(1.0)
    tgt_m = soft_t[:, 0:1].clamp(0.0, 1.0)
    tgt_r = soft_t[:, 1:2].clamp(0.0, 1.0)
    bce_m = (F.binary_cross_entropy_with_logits(logits[:, 0:1], tgt_m, reduction="none") * valid).sum() / denom
    pm = logits[:, 0:1].sigmoid() * valid
    tm = tgt_m * valid
    dice_m = 1.0 - (2.0 * (pm * tm).sum() + 1.0) / (pm.sum() + tm.sum() + 1.0)
    bce_r = (F.binary_cross_entropy_with_logits(logits[:, 1:2], tgt_r, reduction="none") * valid).sum() / denom
    pr = logits[:, 1:2].sigmoid()
    l1_r = (F.smooth_l1_loss(pr, tgt_r, beta=0.05, reduction="none") * (1.0 + 4.0 * tgt_r) * valid).sum() / denom
    loss = (bce_m + dice_m) + 0.80 * (bce_r + l1_r)

    # Topology-preserving Soft-clDice distillation on Test domain (gentle 0.30 weight)
    from losses import masked_soft_cldice
    loss = loss + 0.30 * masked_soft_cldice(logits[:, 0:1], tgt_m, valid, iters=5)
    return loss


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


def evaluate_val_mosaics(model, val_mosaics, val_rows, truth_by_id, win_size=768, stride=384,
                         batch_size=8, tta=4, input_scale=1.0, net_size=0, ridge_alpha=0.25, t_hi=0.38, t_lo=0.25,
                         min_comp_m=10.0, min_spur_m=3.0, max_bridge_m=6.0, min_bridge_prob=0.14,
                         workers=8, return_maps=False, ms_scales=(1.0,), return_geom=False, context_rgb_index=None):
    t0 = time.monotonic()
    maps = []
    pred_by_id = {}
    for m in val_mosaics:
        res = predict_mosaic_multiscale(model, m, win_size=win_size, stride=stride,
                                        batch_size=batch_size, tta=tta, input_scale=input_scale,
                                        net_size=net_size, ms_scales=ms_scales, return_geom=return_geom,
                                        context_rgb_index=context_rgb_index)
        if return_geom:
            pm, pr, g4 = res
        else:
            pm, pr = res
            g4 = None
        if return_maps:
            maps.append((m["comp_id"], pm, pr, g4))
        geom = vectorize_mosaic_v2(
            pm, pr, m["valid"], m["mpp"],
            ridge_alpha=ridge_alpha, t_hi=t_hi, t_lo=t_lo,
            min_comp_m=min_comp_m, min_spur_m=min_spur_m,
            max_t_bridge_m=max_bridge_m, min_t_prob=min_bridge_prob,
        )
        pred_by_id.update(clip_mosaic_to_tiles(geom, m["tiles"]))
    t_inf = time.monotonic() - t0

    t1 = time.monotonic()
    metrics = evaluate_predictions(val_rows, truth_by_id, pred_by_id, workers=workers, compute_graph=True)
    t_eval = time.monotonic() - t1
    metrics["infer_vec_sec"] = round(t_inf, 1)
    metrics["eval_sec"] = round(t_eval, 1)
    if return_maps:
        return metrics, maps, pred_by_id
    return metrics


def sweep_postproc(val_mosaics, maps, val_rows, truth_by_id, workers=8):
    """Fast sweep of ridge_alpha, t_hi, t_lo on cached val mosaic maps."""
    best = None
    grid = []
    for alpha in (0.15, 0.25, 0.35):
        for t_hi in (0.38, 0.44):
            t_lo = round(max(0.18, t_hi - 0.13), 2)
            pred_by_id = {}
            for m, (_, pm, pr) in zip(val_mosaics, maps):
                sc = (1.0 - alpha) * pm + alpha * pr
                g = vectorize_mosaic(sc, m["valid"], m["mpp"], t_hi=t_hi, t_lo=t_lo,
                                     min_comp_m=10.0, min_spur_m=3.0, max_bridge_m=6.0, min_bridge_prob=0.14)
                pred_by_id.update(clip_mosaic_to_tiles(g, m["tiles"]))
            res = evaluate_predictions(val_rows, truth_by_id, pred_by_id, workers=workers, compute_graph=True)
            ov = res["overall"]
            rec = dict(alpha=alpha, t_hi=t_hi, t_lo=t_lo, **ov)
            grid.append(rec)
            print(f"  [sweep] alpha={alpha:.2f} hi={t_hi:.2f} lo={t_lo:.2f} -> "
                  f"F1={ov['f1']:.5f} (P={ov['precision']:.4f} R={ov['recall']:.4f}) "
                  f"APLS={ov['apls']:.5f} TOPO={ov['topo']:.5f} COMP={ov['composite']:.5f}", flush=True)
            if best is None or ov["composite"] > best["composite"]:
                best = rec
    return best, grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cv-csv", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--arch", type=str, default="dinov3_sat_uper")
    parser.add_argument("--vhr-weights", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=768)
    parser.add_argument("--input-scale", type=float, default=1.0, help="Upsample factor into network (e.g. 1.5 for 512->768 or 640->960)")
    parser.add_argument("--net-size", type=int, default=0, help="Explicit network input size override (e.g. 784 for patch-14 DINOv2/EVA02, 1024 for SAM2)")
    parser.add_argument("--band-half-m", type=float, default=0.95)
    parser.add_argument("--ridge-sigma-m", type=float, default=0.60)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--tversky-beta", type=float, default=0.50)
    parser.add_argument("--w-cldice", type=float, default=0.30)
    parser.add_argument("--out-channels", type=int, default=3, help="3=[mask,ridge,corr] or 8=[+sin2t,cos2t,dx,dy,prox4m]")
    parser.add_argument("--ohem-frac", type=float, default=0.0, help="Hard-pixel fraction for OHEM boost (e.g. 0.25)")
    parser.add_argument("--ohem-boost", type=float, default=2.5)
    parser.add_argument("--w-geom", type=float, default=0.55)
    parser.add_argument("--align-shift-px", type=int, default=0, help="Dynamic EM local quadrant label-shift alignment radius in px (e.g. 5)")
    parser.add_argument("--ignore-outer-m", type=float, default=0.0, help="Noise-tolerant ignore-zone outer radius in metres (e.g. 2.2 ignores 0.85..2.2m road shoulders in centerline mask loss)")
    parser.add_argument("--city-boost", type=float, default=2.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--samples-per-epoch", type=int, default=2400)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--layer-decay", type=float, default=0.88)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--no-rot-aug", action="store_true")
    parser.add_argument("--spacenet-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--spacenet-ratio", type=float, default=0.0)
    parser.add_argument("--spacenet-warmup-epochs", type=int, default=4)
    parser.add_argument("--soft-pseudo-dir", type=Path, default=None, help="Directory of test soft-distillation .npz packs (rgb, valid, pm, pr, city)")
    parser.add_argument("--soft-pseudo-ratio", type=float, default=0.0)
    parser.add_argument("--soft-pseudo-final-ratio", type=float, default=0.10, help="Annealed soft-pseudo ratio on final epoch")
    parser.add_argument("--soft-pseudo-weight", type=float, default=1.0)
    parser.add_argument("--prealign-cities", action="store_true", help="Pre-align Dandora (-0.8,+0.5) & Khayamandi (-0.5,-3.5) GT labels before rotation aug")
    parser.add_argument("--context-rgb-all", action="store_true", help="Fill out-of-split mosaic padding with adjacent competition RGB PNGs (pure RGB only, zero labels)")
    parser.add_argument("--cleanlab-masks", type=Path, default=None, help="Optional .npz of per-tile 256x256 bool valid masks masking unmapped GT roads & shifted tiles")
    parser.add_argument("--ms-tta", type=float, nargs="+", default=[1.0], help="Multi-scale TTA multipliers at final val/test inference (e.g. 0.85 1.0 1.18)")
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=384)
    parser.add_argument("--val-tta", type=int, default=4)
    parser.add_argument("--final-val-tta", type=int, default=8)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--test-stride", type=int, default=384)
    parser.add_argument("--test-tta", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-val-maps", action="store_true")
    parser.add_argument("--predict-test", type=Path, default=None, help="Path to test_spatial.csv to save test mosaic maps")
    parser.add_argument("--resume-weights", type=Path, default=None, help="Optional pretrained/external road weights to init from")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    seed_everything(args.seed + args.fold * 17)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")

    print(f"=== Building mosaics for fold {args.fold} (arch={args.arch}, crop={args.crop_size}) ===", flush=True)
    t0 = time.monotonic()
    truth = load_truth(args.data_dir / "Train.csv")
    if args.fold < 0:
        # 100% Full-Data Championship Mode: train on ALL 7,246 Train.csv tiles!
        fit_rows = []
        for _fk in range(5):
            fit_rows.extend(load_split_rows(args.cv_csv, _fk, "val"))
        val_rows = []
    else:
        fit_rows = load_split_rows(args.cv_csv, args.fold, "fit")
        val_rows = load_split_rows(args.cv_csv, args.fold, "val")
    img_dir = args.data_dir / "images"

    city_prealign = {"dandora": (-0.8, 0.5), "khayamandi": (-0.5, -3.5)} if args.prealign_cities else None
    if city_prealign:
        print(f"Pre-aligning training labels before rotation aug: {city_prealign}", flush=True)
    ctx_rgb = None
    if args.context_rgb_all:
        ctx_csvs = [args.cv_csv]
        if args.predict_test is not None:
            ctx_csvs.append(args.predict_test)
        else:
            cand_test = args.cv_csv.parent / "test_spatial.csv"
            if cand_test.exists():
                ctx_csvs.append(cand_test)
        ctx_rgb = build_rgb_context_index(ctx_csvs, img_dir)
        print(f"Full-Context Seamless RGB enabled: {len(ctx_rgb)} competition RGB tiles indexed (pure RGB only, zero labels)", flush=True)
    cleanlab_masks = None
    if args.cleanlab_masks is not None and args.cleanlab_masks.exists():
        with np.load(args.cleanlab_masks, allow_pickle=False) as cz:
            cleanlab_masks = {k: cz[k].astype(bool) for k in cz.files}
        print(f"Loaded {len(cleanlab_masks)} Cleanlab pixel noise masks from {args.cleanlab_masks}", flush=True)
    fit_store = TileMosaicStore(fit_rows, img_dir, truth_by_id=truth, workers=args.workers, city_prealign=city_prealign, context_rgb_index=ctx_rgb, cleanlab_masks=cleanlab_masks)
    val_mosaics = build_mosaics(val_rows, img_dir, truth_by_id=truth, connectivity=4) if val_rows else []
    print(f"Built fit store ({len(fit_store.tiles)} tiles) and "
          f"{len(val_mosaics)} val mosaics ({len(val_rows)} tiles) in {time.monotonic()-t0:.1f}s", flush=True)

    spacenet_files = []
    if args.spacenet_dir is not None and args.spacenet_ratio > 0:
        for d in args.spacenet_dir:
            if d.exists():
                for p_f in sorted(d.glob("*.npz")):
                    spacenet_files.append(p_f)
                    nm = p_f.name.lower()
                    if ("african_oam" in str(d).lower()) or ("khartoum" in nm) or ("mumbai" in nm):
                        spacenet_files.append(p_f)
        print(f"Co-training with {len(spacenet_files)} weighted external VHR mosaics from {[str(d) for d in args.spacenet_dir]} (ratio={args.spacenet_ratio})", flush=True)

    soft_pseudo_files = []
    if args.soft_pseudo_dir is not None and args.soft_pseudo_ratio > 0:
        soft_pseudo_files = sorted(args.soft_pseudo_dir.glob("*.npz"))
        print(f"Unbiased continuous soft-distillation with {len(soft_pseudo_files)} test mosaics (ratio={args.soft_pseudo_ratio} -> {args.soft_pseudo_final_ratio})", flush=True)

    train_ds = MosaicCropDataset(fit_store, crop_size=args.crop_size,
                                 samples_per_epoch=args.samples_per_epoch,
                                 rot_aug=(not args.no_rot_aug),
                                 seed=args.seed + args.fold * 100,
                                 spacenet_files=spacenet_files,
                                 spacenet_ratio=args.spacenet_ratio,
                                 city_boost_small=args.city_boost,
                                 soft_pseudo_files=soft_pseudo_files,
                                 soft_pseudo_ratio=args.soft_pseudo_ratio)
    # Use 2 workers to keep forked RAM tiny (~3GB total); extract_crop takes <0.3ms so 2 workers easily saturate GPU!
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True,
                              persistent_workers=True, drop_last=True)

    net_size = int(args.net_size) if args.net_size and args.net_size > 0 else int(round(args.crop_size * args.input_scale / 32.0)) * 32
    model = build_model(args.arch, img_size=net_size,
                        vhr_weights_path=str(args.vhr_weights) if args.vhr_weights else None,
                        out_channels=args.out_channels).cuda()
    if args.resume_weights is not None:
        sd = torch.load(args.resume_weights, map_location="cpu", weights_only=True)
        cur_sd = model.state_dict()
        adapted = {}
        for k, v in sd.items():
            if k in cur_sd and cur_sd[k].shape != v.shape:
                if v.ndim >= 1 and cur_sd[k].shape[1:] == v.shape[1:]:
                    nv = cur_sd[k].clone()
                    m_c = min(nv.shape[0], v.shape[0])
                    nv[:m_c] = v[:m_c]
                    adapted[k] = nv
                    print(f"Partially adapted head key {k}: {tuple(v.shape)} -> {tuple(nv.shape)}", flush=True)
                    continue
                print(f"Skipping shape-mismatched key {k}: {tuple(v.shape)} vs {tuple(cur_sd[k].shape)}", flush=True)
                continue
            adapted[k] = v
        missing, unexpected = model.load_state_dict(adapted, strict=False)
        print(f"Loaded resume weights {args.resume_weights}: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model ready on {torch.cuda.get_device_name(0)}: {n_params/1e6:.2f}M trainable / {total_params/1e6:.1f}M total | crop={args.crop_size} -> net={net_size} (scale={args.input_scale}x) | band={args.band_half_m}m ridge={args.ridge_sigma_m}m", flush=True)

    # Lightweight EMA over trainable parameters only (works identically for 300M full-FT and 7B LoRA without duplicating frozen 7B weights!)
    ema_state = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    def update_ema_trainable(decay):
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in ema_state:
                    ema_state[k].mul_(decay).add_(p.data, alpha=1.0 - decay)

    def swap_in_ema():
        backup = {}
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in ema_state:
                    backup[k] = p.data.clone()
                    p.data.copy_(ema_state[k])
        return backup

    def restore_from_backup(backup):
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in backup:
                    p.data.copy_(backup[k])

    def save_best_weights(path):
        # For >1.5B LoRA models, save only trainable params + decoder (~120MB instead of 14GB!)
        if total_params > 1.5e9:
            sd = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
            for k, b in model.named_buffers():
                if not k.startswith("encoder."):
                    sd[k] = b.detach().cpu()
            torch.save(sd, path)
        else:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)

    param_groups = build_param_groups(model, head_lr=args.head_lr, backbone_lr=args.backbone_lr,
                                      layer_decay=args.layer_decay, weight_decay=args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups)
    criterion = MosaicRoadLoss(
        band_half_m=args.band_half_m,
        ridge_sigma_m=args.ridge_sigma_m,
        w_cldice=args.w_cldice,
        focal_gamma=args.focal_gamma,
        pos_weight=args.pos_weight,
        tversky_beta=args.tversky_beta,
        ohem_frac=args.ohem_frac,
        ohem_boost=args.ohem_boost,
        w_geom=args.w_geom,
        align_shift_px=args.align_shift_px,
        ignore_outer_m=args.ignore_outer_m,
    )

    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(20, int(0.06 * total_steps))

    def get_lr_mult(step):
        if step <= warmup_steps:
            return 0.05 + 0.95 * (step / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    history = []
    best_comp = -1.0
    best_epoch = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        # Anneal SpaceNet-3 co-training to 0 after warmup epochs so final convergence is 100% HOTOSM conventions!
        if args.spacenet_ratio > 0 and args.spacenet_warmup_epochs > 0:
            train_ds.spacenet_ratio = args.spacenet_ratio if epoch <= args.spacenet_warmup_epochs else 0.0
        if args.soft_pseudo_ratio > 0:
            train_ds.soft_pseudo_ratio = args.soft_pseudo_final_ratio if epoch == args.epochs else args.soft_pseudo_ratio
        model.train()
        t_ep = time.monotonic()
        agg = {}
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for bi, (imgs, dist_m, valid, is_soft, soft_t) in enumerate(train_loader):
            imgs = imgs.cuda(non_blocking=True)
            dist_m = dist_m.cuda(non_blocking=True)
            valid = valid.cuda(non_blocking=True)
            is_soft = is_soft.cuda(non_blocking=True)
            soft_t = soft_t.cuda(non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_in = F.interpolate(imgs, size=(net_size, net_size), mode="bilinear", align_corners=False) if net_size != args.crop_size else imgs
                logits = model(x_in)
                if net_size != args.crop_size:
                    logits = F.interpolate(logits.float(), size=(args.crop_size, args.crop_size), mode="bilinear", align_corners=False)
            logits_f = logits.float()
            soft_mask = is_soft > 0.5
            gt_mask = ~soft_mask
            align_on = (epoch >= 2)
            if soft_mask.any() and gt_mask.any():
                loss_gt, stats = criterion(logits_f[gt_mask], dist_m[gt_mask], valid[gt_mask], align_active=align_on)
                loss_soft = _soft_distill_loss(logits_f[soft_mask], soft_t[soft_mask], valid[soft_mask])
                n_gt = float(gt_mask.sum().item())
                n_sf = float(soft_mask.sum().item())
                loss = (n_gt * loss_gt + n_sf * args.soft_pseudo_weight * loss_soft) / (n_gt + n_sf)
                stats["soft_loss"] = float(loss_soft.item())
            elif soft_mask.any():
                loss_soft = _soft_distill_loss(logits_f, soft_t, valid)
                loss = args.soft_pseudo_weight * loss_soft
                stats = {"loss": float(loss.item()), "bce": 0.0, "dice": 0.0, "cldice": 0.0, "ridge": 0.0, "soft_loss": float(loss_soft.item())}
            else:
                loss, stats = criterion(logits_f, dist_m, valid, align_active=align_on)
            (loss / args.grad_accum).backward()

            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v
            n_batches += 1

            if (bi + 1) % args.grad_accum == 0:
                global_step += 1
                mult = get_lr_mult(global_step)
                for g in optimizer.param_groups:
                    g["lr"] = g["peak_lr"] * mult
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                # Warm up EMA decay gently in early steps
                eff_decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                update_ema_trainable(eff_decay)

        ep_sec = time.monotonic() - t_ep
        row = {"epoch": epoch, "step": global_step, "train_sec": round(ep_sec, 1),
               **{k: round(v / max(1, n_batches), 5) for k, v in agg.items()}}

        do_eval = bool(val_mosaics) and ((epoch % args.eval_every == 0) or (epoch == args.epochs))
        if do_eval:
            backup = swap_in_ema() if epoch >= 2 else None
            metrics = evaluate_val_mosaics(
                model, val_mosaics, val_rows, truth,
                win_size=args.crop_size, stride=args.val_stride,
                batch_size=max(4, args.batch_size), tta=args.val_tta,
                input_scale=args.input_scale, net_size=net_size,
                workers=args.workers, context_rgb_index=ctx_rgb,
            )
            ov = metrics["overall"]
            row.update({
                "val_f1": round(ov["f1"], 5),
                "val_prec": round(ov["precision"], 5),
                "val_rec": round(ov["recall"], 5),
                "val_apls": round(ov["apls"], 5),
                "val_topo": round(ov["topo"], 5),
                "val_comp": round(ov["composite"], 5),
                "val_empty_fp_m": round(ov["empty_fp_m_per_tile"], 2),
                "val_by_city": {c: {k: round(v, 4) for k, v in d.items() if k in ("f1", "apls", "topo", "composite")}
                                for c, d in metrics["by_city"].items()},
            })
            if ov["composite"] > best_comp:
                best_comp = ov["composite"]
                best_epoch = epoch
                save_best_weights(args.out_dir / "best.pt")
            if backup is not None:
                restore_from_backup(backup)
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={row['loss']:.4f} cl={row['cldice']:.4f} "
                  f"({ep_sec:.1f}s) | VAL F1={ov['f1']:.5f} (P={ov['precision']:.4f} R={ov['recall']:.4f}) "
                  f"APLS={ov['apls']:.5f} TOPO={ov['topo']:.5f} COMP={ov['composite']:.5f} "
                  f"[best={best_comp:.5f}@ep{best_epoch}]", flush=True)
            for c, d in metrics["by_city"].items():
                print(f"    city={c:10s} F1={d['f1']:.4f} APLS={d['apls']:.4f} TOPO={d['topo']:.4f} COMP={d['composite']:.4f}", flush=True)
        else:
            if (not val_mosaics) and epoch == args.epochs:
                backup = swap_in_ema() if epoch >= 2 else None
                best_epoch = epoch
                save_best_weights(args.out_dir / "best.pt")
                if backup is not None:
                    restore_from_backup(backup)
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={row['loss']:.4f} bce={row['bce']:.4f} "
                  f"dice={row['dice']:.4f} cl={row['cldice']:.4f} ridge={row['ridge']:.4f} ({ep_sec:.1f}s)", flush=True)

        history.append(row)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    # Load best checkpoint, run final val TTA, optional post-processing sweep, and save val/test maps
    print(f"\n=== Final Best-Model Evaluation (best epoch {best_epoch}, {args.final_val_tta}-view TTA) ===", flush=True)
    if (args.out_dir / "best.pt").exists():
        model.load_state_dict(torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=True), strict=False)
    model.cuda().eval()

    save_geom = (args.out_channels >= 8)
    if val_mosaics:
        final_metrics, val_maps, _ = evaluate_val_mosaics(
            model, val_mosaics, val_rows, truth,
            win_size=args.crop_size, stride=args.val_stride,
            batch_size=max(8, args.batch_size * 4), tta=args.final_val_tta,
            input_scale=args.input_scale, net_size=net_size,
            workers=args.workers, return_maps=True, ms_scales=tuple(args.ms_tta),
            return_geom=save_geom, context_rgb_index=ctx_rgb,
        )
        print("Default postproc final TTA:", json.dumps(final_metrics["overall"], indent=2), flush=True)

        if args.skip_sweep:
            best_pp, grid = final_metrics["overall"], []
        else:
            best_pp, grid = sweep_postproc(val_mosaics, [(c, pm, pr) for c, pm, pr, _ in val_maps], val_rows, truth, workers=args.workers)
            print("BEST POSTPROC:", json.dumps(best_pp, indent=2), flush=True)
        summary = {
            "arch": args.arch, "fold": args.fold, "crop_size": args.crop_size,
            "best_epoch": best_epoch,
            "default_final_tta": final_metrics,
            "best_postproc": best_pp,
            "sweep": grid,
        }
        (args.out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        if args.save_val_maps:
            val_dir = args.out_dir / "val_maps"
            val_dir.mkdir(exist_ok=True)
            for cid, pm, pr, g4 in val_maps:
                kw = dict(
                    mask=np.clip(np.rint(pm * 255), 0, 255).astype(np.uint8),
                    ridge=np.clip(np.rint(pr * 255), 0, 255).astype(np.uint8),
                )
                if g4 is not None:
                    kw["geom4"] = _pack_geom4_i8(g4, pm)
                np.savez_compressed(val_dir / f"comp_{cid:03d}.npz", **kw)
            print(f"Saved {len(val_maps)} val mosaic probability maps to {val_dir} (geom4={save_geom})", flush=True)
    else:
        (args.out_dir / "final_summary.json").write_text(json.dumps({"arch": args.arch, "fold": args.fold, "full_data": True, "best_epoch": best_epoch}, indent=2) + "\n")

    if args.predict_test is not None:
        save_conn = (args.out_channels >= 24)
        print(f"\n=== Running Full-Mosaic {args.test_tta}-TTA Inference on Test Set (geom={save_geom}, conn3={save_conn}) ===", flush=True)
        test_rows = load_test_rows(args.predict_test)
        test_mosaics = build_mosaics(test_rows, img_dir, truth_by_id=None, connectivity=4)
        test_dir = args.out_dir / "test_maps"
        test_dir.mkdir(exist_ok=True)
        t_ts = time.monotonic()
        for m in test_mosaics:
            res = predict_mosaic_multiscale(model, m, win_size=args.crop_size,
                                            stride=args.test_stride,
                                            batch_size=max(8, args.batch_size * 4), tta=args.test_tta,
                                            input_scale=args.input_scale, net_size=net_size,
                                            ms_scales=tuple(args.ms_tta), return_geom=save_geom,
                                            return_conn=save_conn, context_rgb_index=ctx_rgb)
            pm, pr = res[0], res[1]
            idx = 2
            g4 = res[idx] if save_geom else None
            if save_geom:
                idx += 1
            c3 = res[idx] if save_conn else None
            kw = dict(
                mask=np.clip(np.rint(pm * 255), 0, 255).astype(np.uint8),
                ridge=np.clip(np.rint(pr * 255), 0, 255).astype(np.uint8),
            )
            if g4 is not None:
                kw["geom4"] = _pack_geom4_i8(g4, pm)
            if c3 is not None:
                kw["conn3"] = np.clip(np.rint(c3 * 255), 0, 255).astype(np.uint8)
            np.savez_compressed(test_dir / f"comp_{m['comp_id']:03d}.npz", **kw)
        print(f"Saved {len(test_mosaics)} test mosaic maps in {time.monotonic()-t_ts:.1f}s", flush=True)


if __name__ == "__main__":
    main()
