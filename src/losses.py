"""Topology-aware multi-task losses with strict valid-pixel masking for mosaic training.

Targets derived dynamically on GPU from exact quantized distance-to-centerline (metres):
- mask_2m:   centerline band (dist <= band_half_m) -> (Focal-)BCE + Soft-Tversky/Dice + Soft-clDice
- ridge:     sharp Gaussian ridge exp(-0.5 * (dist / ridge_sigma_m)^2) -> BCE + road-weighted SmoothL1
- corridor:  wider road context (dist <= corridor_half_m) -> BCE + SoftDice
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img, iters=5):
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters - 1):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def masked_bce_tversky(
    logits,
    target,
    valid,
    bce_weight=1.0,
    dice_weight=1.0,
    pos_weight=None,
    focal_gamma=0.0,
    tversky_beta=0.5,
    ohem_frac=0.0,
    ohem_boost=2.5,
):
    """(Focal-)BCE + Optional OHEM Hard-Example Boost + Global Soft-Tversky/Dice strictly over valid mosaic pixels."""
    if pos_weight is not None and pos_weight != 1.0:
        pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
        bce_map = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    else:
        bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")

    prob_raw = logits.sigmoid()
    if focal_gamma > 0.0:
        pt = target * prob_raw + (1.0 - target) * (1.0 - prob_raw)
        focal_mod = (1.0 - pt).clamp_min(1e-6).pow(focal_gamma)
        bce_map = bce_map * focal_mod * (1.0 + focal_gamma)

    if ohem_frac > 0.0 and ohem_boost > 1.0:
        with torch.no_grad():
            # Noise-robust Band-Pass OHEM: boost genuine hard footpaths while refusing to amplify extreme (>3.5 BCE) misregistered label outliers!
            bce_clean = bce_map.clamp_max(3.5)
            flat_v = (bce_clean * valid).flatten(1)
            k = max(1, int(flat_v.shape[1] * float(ohem_frac)))
            thr = torch.kthvalue(flat_v, flat_v.shape[1] - k + 1, dim=1).values.view(-1, 1, 1, 1)
            hard = ((bce_map >= thr) & (bce_map <= 4.0)).float()
            w_ohem = (1.0 + (float(ohem_boost) - 1.0) * hard) * valid
        bce = (bce_map * w_ohem).sum() / w_ohem.sum().clamp_min(1.0)
    else:
        denom = valid.sum().clamp_min(1.0)
        bce = (bce_map * valid).sum() / denom

    prob = prob_raw * valid
    tgt = target * valid
    tp = (prob * tgt).sum()
    fp = (prob * (1.0 - tgt)).sum()
    fn = ((1.0 - prob) * tgt).sum()
    alpha = 1.0 - tversky_beta
    tversky = 1.0 - (tp + 1.0) / (tp + alpha * fp + tversky_beta * fn + 1.0)
    return bce_weight * bce + dice_weight * tversky, bce, tversky


def masked_soft_cldice(logits, target, valid, iters=5, smooth=1.0):
    """Differentiable topological clDice loss over valid mosaic pixels."""
    prob = logits.sigmoid() * valid
    tgt = target * valid
    skel_p = _soft_skel(prob, iters) * valid
    skel_t = _soft_skel(tgt, iters) * valid
    tprec = ((skel_p * tgt).sum() + smooth) / (skel_p.sum() + smooth)
    tsens = ((skel_t * prob).sum() + smooth) / (skel_t.sum() + smooth)
    cl_dice = 2.0 * (tprec * tsens) / (tprec + tsens + 1e-8)
    return 1.0 - cl_dice


def align_dist_to_pred_quadrants(
    pred_ridge_prob,
    dist_m,
    valid,
    max_shift_px=5,
    quad_size=256,
    reg_weight=0.06,
    min_gain=1.12,
    damp=0.80,
):
    """Zero-leakage on-GPU dynamic EM local label re-registration per quadrant (fixes +/-1-2m OSM shift noise!).

    For each (quad_size x quad_size) sub-tile, finds integer shift (dx, dy) in [-max_shift_px..+max_shift_px]
    maximizing correlation between detached pred_ridge_prob and GT ridge exp(-0.5*(dist/0.60)^2), regularized
    toward (0, 0) so straight roads never drift along their tangent. Shifts dist_m & valid cleanly by (dx, dy).
    """
    if max_shift_px <= 0:
        return dist_m, valid, 0.0

    with torch.no_grad():
        B, _, H, W = dist_m.shape
        S = int(max_shift_px)
        K = 2 * S + 1
        gt_r = torch.exp(-0.5 * (dist_m / 0.60).square()) * (dist_m < 4.0).float() * valid
        pr = pred_ridge_prob.detach() * valid

        # Precompute quadratic zero-shift penalty grid (K, K)
        offs = torch.arange(-S, S + 1, device=dist_m.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(offs, offs, indexing="ij")
        pen = float(reg_weight) * (gx * gx + gy * gy) / float(S * S)  # (K, K)

        dist_out = dist_m.clone()
        val_out = valid.clone()
        shifts_applied = []

        # Pad once for clean quadrant slicing
        d_pad = F.pad(dist_m, (S, S, S, S), mode="replicate")
        v_pad = F.pad(valid, (S, S, S, S), mode="constant", value=0.0)
        g_pad = F.pad(gt_r, (S, S, S, S), mode="constant", value=0.0)

        for y0 in range(0, H, quad_size):
            y1 = min(H, y0 + quad_size)
            qh = y1 - y0
            if qh < 64:
                continue
            for x0 in range(0, W, quad_size):
                x1 = min(W, x0 + quad_size)
                qw = x1 - x0
                if qw < 64:
                    continue
                # Extract (B, 1, qh, qw) prediction and (B, 1, qh+2S, qw+2S) padded GT ridge
                p_q = pr[:, :, y0:y1, x0:x1]
                g_q = g_pad[:, :, y0:y1 + 2 * S, x0:x1 + 2 * S]

                # Grouped conv2d: input (1, B, qh+2S, qw+2S), weight (B, 1, qh, qw), groups=B -> (1, B, K, K)
                # Output at [dy_idx, dx_idx] = sum_{u,v} g_q[u + dy_idx, v + dx_idx] * p_q[u, v]
                # where dy = dy_idx - S, dx = dx_idx - S -> aligns g_q(y+dy, x+dx) with p_q(y, x)!
                corr = F.conv2d(g_q.transpose(0, 1), p_q, groups=B).squeeze(0)  # (B, K, K)

                for b in range(B):
                    if p_q[b].sum() < 15.0 or gt_r[b, 0, y0:y1, x0:x1].sum() < 15.0:
                        continue
                    c_map = corr[b]
                    c_zero = float(c_map[S, S].item())
                    if c_zero < 1e-4:
                        continue
                    score = c_map - (pen * c_zero)
                    flat_idx = int(torch.argmax(score).item())
                    iy, ix = divmod(flat_idx, K)
                    raw_dy, raw_dx = iy - S, ix - S
                    if (raw_dx == 0 and raw_dy == 0) or float(c_map[iy, ix].item()) < float(min_gain) * c_zero:
                        continue
                    ady = int(round(raw_dy * float(damp)))
                    adx = int(round(raw_dx * float(damp)))
                    if adx == 0 and ady == 0:
                        continue
                    sy0 = y0 + S + ady
                    sx0 = x0 + S + adx
                    dist_out[b, 0, y0:y1, x0:x1] = d_pad[b, 0, sy0:sy0 + qh, sx0:sx0 + qw]
                    val_out[b, 0, y0:y1, x0:x1] = valid[b, 0, y0:y1, x0:x1] * v_pad[b, 0, sy0:sy0 + qh, sx0:sx0 + qw]
                    shifts_applied.append((adx * adx + ady * ady) ** 0.5)

        mean_sh = float(sum(shifts_applied) / max(1, len(shifts_applied))) if shifts_applied else 0.0
        return dist_out, val_out, mean_sh


class MosaicRoadLoss(nn.Module):
    def __init__(
        self,
        band_half_m=0.95,
        ridge_sigma_m=0.60,
        corridor_half_m=2.25,
        w_mask=1.0,
        w_cldice=0.30,
        w_ridge=0.80,
        w_corridor=0.35,
        cldice_iters=5,
        focal_gamma=0.0,
        pos_weight=1.0,
        tversky_beta=0.50,
        ohem_frac=0.0,
        ohem_boost=2.5,
        w_geom=0.55,
        w_conn=0.60,
        align_shift_px=0,
        ignore_outer_m=0.0,
    ):
        super().__init__()
        self.band_half_m = band_half_m
        self.ridge_sigma_m = ridge_sigma_m
        self.corridor_half_m = corridor_half_m
        self.w_mask = w_mask
        self.w_cldice = w_cldice
        self.w_ridge = w_ridge
        self.w_corridor = w_corridor
        self.cldice_iters = cldice_iters
        self.focal_gamma = focal_gamma
        self.pos_weight = pos_weight
        self.tversky_beta = tversky_beta
        self.ohem_frac = ohem_frac
        self.ohem_boost = ohem_boost
        self.w_geom = w_geom
        self.w_conn = w_conn
        self.align_shift_px = int(align_shift_px)
        self.ignore_outer_m = float(ignore_outer_m)

    def forward(self, logits, dist_m, valid, align_active=True):
        """
        Args:
            logits: (B, 3 or 8, H, W) float32 -> [mask, ridge, corridor, (sin2t, cos2t, dx, dy, prox4m)]
            dist_m: (B, 1, H, W) float32 -> exact distance to centerline in metres
            valid:  (B, 1, H, W) float32 -> 1.0 on observed tile pixels, 0.0 on padding
        """
        mean_sh = 0.0
        if self.align_shift_px > 0 and align_active:
            dist_m, valid, mean_sh = align_dist_to_pred_quadrants(
                logits[:, 1:2].sigmoid(), dist_m, valid, max_shift_px=self.align_shift_px
            )
        t_mask = (dist_m <= self.band_half_m).float()
        t_ridge = torch.exp(-0.5 * (dist_m / self.ridge_sigma_m).square())
        t_ridge = torch.where(dist_m < 4.0, t_ridge, torch.zeros_like(t_ridge))
        t_corr = (dist_m <= self.corridor_half_m).float()

        # Noise-tolerant Ignore-Zone for centerline mask: never slap hard-negative loss on road shoulders (band_half_m .. ignore_outer_m)!
        if self.ignore_outer_m > self.band_half_m:
            valid_mask = valid * ((dist_m <= self.band_half_m) | (dist_m > self.ignore_outer_m)).float()
        else:
            valid_mask = valid

        l_mask, bce_m, dice_m = masked_bce_tversky(
            logits[:, 0:1], t_mask, valid_mask,
            pos_weight=self.pos_weight,
            focal_gamma=self.focal_gamma,
            tversky_beta=self.tversky_beta,
            ohem_frac=self.ohem_frac,
            ohem_boost=self.ohem_boost,
        )
        l_cl = masked_soft_cldice(logits[:, 0:1], t_mask, valid_mask, iters=self.cldice_iters) if self.w_cldice > 0 else logits.new_zeros(())

        denom = valid.sum().clamp_min(1.0)
        r_logits = logits[:, 1:2]
        r_bce_map = F.binary_cross_entropy_with_logits(r_logits, t_ridge, reduction="none")
        if self.focal_gamma > 0.0:
            r_w_bce = (1.0 + 2.0 * t_corr) * valid
            r_bce = (r_bce_map * r_w_bce).sum() / r_w_bce.sum().clamp_min(1.0)
        else:
            r_bce = (r_bce_map * valid).sum() / denom
        r_prob = r_logits.sigmoid()
        r_w = (1.0 + 5.0 * t_corr) * valid
        r_l1 = (F.smooth_l1_loss(r_prob, t_ridge, beta=0.05, reduction="none") * r_w).sum() / r_w.sum().clamp_min(1.0)
        l_ridge = r_bce + 2.0 * r_l1

        l_corr, _, _ = masked_bce_tversky(
            logits[:, 2:3], t_corr, valid,
            tversky_beta=self.tversky_beta,
            ohem_frac=self.ohem_frac,
            ohem_boost=self.ohem_boost,
        )

        total = self.w_mask * l_mask + self.w_cldice * l_cl + self.w_ridge * l_ridge + self.w_corridor * l_corr
        stats = {
            "loss": float(total.detach()),
            "bce": float(bce_m.detach()),
            "dice": float(dice_m.detach()),
            "cldice": float(l_cl.detach()),
            "ridge": float(l_ridge.detach()),
            "corr": float(l_corr.detach()),
            "align_sh": float(mean_sh),
        }

        # Exact Eikonal 8-channel geometric supervision: orientation (sin2t, cos2t) + sub-pixel offset (dx, dy) + dense proximity!
        if logits.shape[1] >= 8 and self.w_geom > 0:
            with torch.no_grad():
                d_pad = F.pad(dist_m, (1, 1, 1, 1), mode="replicate")
                gx = 0.5 * (d_pad[:, :, 1:-1, 2:] - d_pad[:, :, 1:-1, :-2])
                gy = 0.5 * (d_pad[:, :, 2:, 1:-1] - d_pad[:, :, :-2, 1:-1])
                gnorm = torch.sqrt(gx * gx + gy * gy + 1e-8)
                nx = gx / gnorm
                ny = gy / gnorm
                # Tangent t = (-ny, nx) -> sin(2theta) = -2*nx*ny, cos(2theta) = ny^2 - nx^2 (180-deg invariant!)
                t_sin2 = -2.0 * nx * ny
                t_cos2 = ny * ny - nx * nx
                # Sub-pixel vector offset pointing TO nearest GT centerline, normalized by 2.5m -> [-1, 1]
                d_norm = (dist_m / 2.5).clamp(0.0, 1.0)
                t_dx = -d_norm * nx
                t_dy = -d_norm * ny
                t_prox = (1.0 - dist_m / 4.0).clamp(0.0, 1.0)
                # Orientation mask: off-centerline road pixels with crisp gradient (0.15m..2.25m)
                m_ori = ((dist_m >= 0.15) & (dist_m <= 2.25) & (gnorm > 0.05) & (valid > 0.5)).float()
                m_off = ((dist_m <= 2.50) & (valid > 0.5)).float()
                # Also anchor exact centerline pixels (dist < 0.15m) to (0, 0) offset
                t_dx = torch.where(dist_m < 0.15, torch.zeros_like(t_dx), t_dx)
                t_dy = torch.where(dist_m < 0.15, torch.zeros_like(t_dy), t_dy)

            p_ori = torch.tanh(logits[:, 3:5])
            p_off = torch.tanh(logits[:, 5:7])
            p_prox = logits[:, 7:8].sigmoid()

            l_ori = (F.smooth_l1_loss(p_ori, torch.cat([t_sin2, t_cos2], dim=1), beta=0.1, reduction="none") * m_ori).sum() / (2.0 * m_ori.sum().clamp_min(1.0))
            l_off = (F.smooth_l1_loss(p_off, torch.cat([t_dx, t_dy], dim=1), beta=0.05, reduction="none") * m_off).sum() / (2.0 * m_off.sum().clamp_min(1.0))
            pw_prox = (1.0 + 4.0 * t_corr) * valid
            l_prox = (F.smooth_l1_loss(p_prox, t_prox, beta=0.05, reduction="none") * pw_prox).sum() / pw_prox.sum().clamp_min(1.0)
            l_geom = l_ori + 1.5 * l_off + 1.5 * l_prox
            total = total + self.w_geom * l_geom
            stats["loss"] = float(total.detach())
            stats["geom"] = float(l_geom.detach())

        # CoANet Multi-Scale Directional Connectivity Cube:
        #   out_channels >= 24 -> 16 ch (8 dirs x r in {3px=0.9m, 9px=2.7m})
        #   out_channels >= 32 -> 24 ch (8 dirs x r in {3px=0.9m, 9px=2.7m, 21px=6.3m} spanning full tree canopies!)
        if logits.shape[1] >= 24 and self.w_conn > 0:
            radii = (3, 9, 21) if logits.shape[1] >= 32 else (3, 9)
            n_conn = 8 * len(radii)
            with torch.no_grad():
                road_c = (dist_m <= max(self.band_half_m, 0.85)).float()
                road_mid = (dist_m <= 1.45).float()
                dirs = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
                t_conns = []
                v_conns = []
                H_c, W_c = road_c.shape[-2], road_c.shape[-1]
                for r in radii:
                    r_pad = F.pad(road_c, (r, r, r, r), mode="constant", value=0.0)
                    m_pad = F.pad(road_mid if r >= 15 else road_c, (r, r, r, r), mode="constant", value=0.0)
                    v_pad = F.pad(valid, (r, r, r, r), mode="constant", value=0.0)
                    rm = r // 2
                    for dy, dx in dirs:
                        y_end, x_end = r + dy * r, r + dx * r
                        y_mid, x_mid = r + dy * rm, r + dx * rm
                        end_r = r_pad[:, :, y_end:y_end + H_c, x_end:x_end + W_c]
                        mid_r = m_pad[:, :, y_mid:y_mid + H_c, x_mid:x_mid + W_c]
                        end_v = v_pad[:, :, y_end:y_end + H_c, x_end:x_end + W_c]
                        t_conns.append(road_c * mid_r * end_r)
                        v_conns.append(valid * end_v)
                t_conn = torch.cat(t_conns, dim=1)  # (B, 16 or 24, H, W)
                v_conn = torch.cat(v_conns, dim=1)
            c_logits = logits[:, 8:8 + n_conn]
            c_bce = (F.binary_cross_entropy_with_logits(c_logits, t_conn, reduction="none") * v_conn).sum() / v_conn.sum().clamp_min(1.0)
            c_prob = c_logits.sigmoid() * v_conn
            c_tgt = t_conn * v_conn
            c_tp = (c_prob * c_tgt).sum()
            c_dice = 1.0 - (2.0 * c_tp + 1.0) / (c_prob.sum() + c_tgt.sum() + 1.0)
            l_conn = c_bce + c_dice
            total = total + self.w_conn * l_conn
            stats["loss"] = float(total.detach())
            stats["conn"] = float(l_conn.detach())

        return total, stats
