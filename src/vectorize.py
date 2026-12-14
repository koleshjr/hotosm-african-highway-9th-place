"""Global mosaic graph vectorization and exact per-tile WKT clipping.

Operates on full stitched contiguous probability/ridge mosaics so that:
1. Priority-ordered ridge-crest thinning (C 1024-bucket 8-simple-point LUT) locks the 1-px skeleton
   strictly onto the continuous Gaussian ridge peak while preserving exact 2D topology.
2. Sub-pixel normal-profile ridge recentering + zero-shrinkage Taubin polyline smoothing eliminate
   pixel-staircase arc-length inflation (huge F1 + APLS + TOPO gains without corner cutting).
3. Exact-noded dual-stage gap bridging (mutual collinear occlusion bridging + T-junction projection
   onto simplified lines + shapely.union_all) reconnects tree-canopy/shadow breaks cleanly.
4. Global min-component filtering preserves tile-corner road snippets before exact [0, 256] clipping.
"""
from collections import defaultdict
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_propagation,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
    maximum_filter,
)
from scipy.spatial import cKDTree
from skimage.morphology import disk, thin
import shapely
from shapely.geometry import LineString, MultiLineString, Point

CONN8 = np.ones((3, 3), dtype=bool)
_PRIO_LIB = None


def _get_priority_thin_lib():
    global _PRIO_LIB
    if _PRIO_LIB is not None:
        return _PRIO_LIB
    here = Path(__file__).resolve().parent
    so_path = here / "libpriority_thin.so"
    c_path = here / "priority_thin.c"
    if not so_path.exists() and c_path.exists():
        for cc in ("clang", "gcc"):
            try:
                subprocess.run(
                    [cc, "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
                    check=True, capture_output=True,
                )
                break
            except Exception:
                continue
    if so_path.exists():
        lib = ctypes.CDLL(str(so_path))
        lib.priority_thin_inplace.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        _PRIO_LIB = lib
    else:
        _PRIO_LIB = False
    return _PRIO_LIB


def priority_thin(fg_bool, prio_float, edt_tie=0.04, smooth_sigma=0.6):
    """Exact 8-simple-point priority-ordered thinning (peels lowest priority pixels first)."""
    lib = _get_priority_thin_lib()
    if not lib:
        return thin(np.pad(fg_bool, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
    H, W = fg_bool.shape
    fg = np.zeros((H + 2, W + 2), dtype=np.uint8)
    fg[1:-1, 1:-1] = fg_bool.astype(np.uint8)
    p = prio_float.astype(np.float32)
    if smooth_sigma > 0:
        p = gaussian_filter(p, sigma=smooth_sigma)
    if edt_tie > 0:
        edt = distance_transform_edt(fg_bool).astype(np.float32)
        edt = np.minimum(edt / 8.0, 1.0)
        p = p + edt_tie * edt
    pmax = float(p.max())
    if pmax > 1e-6:
        p = np.clip(p / pmax, 0.0, 1.0)
    prio_u16 = np.zeros((H + 2, W + 2), dtype=np.uint16)
    prio_u16[1:-1, 1:-1] = np.clip(np.rint(p * 1023.0), 0, 1023).astype(np.uint16)
    lib.priority_thin_inplace(fg.ctypes.data, prio_u16.ctypes.data, H + 2, W + 2)
    return fg[1:-1, 1:-1].astype(bool)


def _skeleton_to_polylines(skel):
    """Extract clean maximal 8-connected polylines between junctions/endpoints (including loops)."""
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return []

    pixels = set(zip(ys.tolist(), xs.tolist()))
    adj = {}
    for r, c in pixels:
        nbs = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p = (r + dr, c + dc)
            if p in pixels:
                nbs.append(p)
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            p = (r + dr, c + dc)
            if p in pixels and (r + dr, c) not in pixels and (r, c + dc) not in pixels:
                nbs.append(p)
        adj[(r, c)] = nbs

    visited_edges = set()
    paths = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    special = [p for p, nbs in adj.items() if len(nbs) != 2]
    for start in special:
        for nxt in adj[start]:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            path = [start, nxt]
            prev, curr = start, nxt
            while len(adj[curr]) == 2:
                a, b = adj[curr]
                cand = b if a == prev else a
                ek2 = edge_key(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(cand)
                prev, curr = curr, cand
            paths.append(path)

    for start, nbs in adj.items():
        if len(nbs) != 2:
            continue
        for nxt in nbs:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            path = [start, nxt]
            prev, curr = start, nxt
            while True:
                a, b = adj[curr]
                cand = b if a == prev else a
                ek2 = edge_key(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(cand)
                prev, curr = curr, cand
                if curr == start:
                    break
            paths.append(path)

    return paths, adj


def _prune_spurs(paths, adj, min_spur_px):
    """Iteratively remove short dangling spurs (one end deg==1, other end deg>=3)."""
    if min_spur_px <= 0 or not paths:
        return paths

    edges = {i: list(p) for i, p in enumerate(paths)}
    for _ in range(3):
        deg = defaultdict(int)
        for p in edges.values():
            deg[p[0]] += 1
            deg[p[-1]] += 1
        to_remove = []
        for idx, p in edges.items():
            if p[0] == p[-1]:
                continue
            d0, d1 = deg[p[0]], deg[p[-1]]
            is_spur = (d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3)
            if is_spur and (len(p) - 1) < min_spur_px:
                to_remove.append(idx)
        if not to_remove:
            break
        for idx in to_remove:
            del edges[idx]
    return list(edges.values())


def _prune_cross_rungs(paths, g4, mpp, max_rung_m=7.0, max_align=-0.40):
    """Prune short rungs between two deg>=3 junctions running perpendicular to predicted orientation."""
    if not paths or g4 is None:
        return paths
    s2_map, c2_map = g4[0], g4[1]
    deg = defaultdict(int)
    for p in paths:
        deg[p[0]] += 1
        deg[p[-1]] += 1
    max_rung_px = max_rung_m / mpp
    kept = []
    for p in paths:
        if p[0] != p[-1] and deg[p[0]] >= 3 and deg[p[-1]] >= 3 and (len(p) - 1) <= max_rung_px:
            dy = float(p[-1][0] - p[0][0])
            dx = float(p[-1][1] - p[0][1])
            nrm = float(np.hypot(dx, dy))
            if nrm >= 1.5:
                ux, uy = dx / nrm, dy / nrm
                u_s2 = 2.0 * ux * uy
                u_c2 = ux * ux - uy * uy
                rs = np.array([q[0] for q in p], dtype=np.float64)
                cs = np.array([q[1] for q in p], dtype=np.float64)
                s2 = map_coordinates(s2_map, [rs, cs], order=1, mode="nearest")
                c2 = map_coordinates(c2_map, [rs, cs], order=1, mode="nearest")
                if float((s2 * u_s2 + c2 * u_c2).mean()) < max_align:
                    continue
        kept.append(p)
    return kept


def _snap_polyline_eikonal(coords_xy, dx_map, dy_map, mpp, alpha=0.35, max_shift_px=3.5, snap_junc=True, smooth_passes=2):
    """Water-tight 2D Eikonal offset snapping of polyline vertices (and shared junctions) onto GT centerline."""
    n = len(coords_xy)
    if n < 2 or alpha <= 0:
        return coords_xy
    pts = np.asarray(coords_xy, dtype=np.float64).copy()
    scale_px = (2.5 / mpp) * float(alpha)
    sx = pts[:, 0] - 0.5
    sy = pts[:, 1] - 0.5
    vx = map_coordinates(dx_map, [sy, sx], order=1, mode="nearest") * scale_px
    vy = map_coordinates(dy_map, [sy, sx], order=1, mode="nearest") * scale_px
    mag = np.hypot(vx, vy)
    clip_r = np.where(mag > max_shift_px, max_shift_px / np.maximum(mag, 1e-6), 1.0)
    vx *= clip_r
    vy *= clip_r
    if not snap_junc:
        vx[0] = vy[0] = vx[-1] = vy[-1] = 0.0
    # Smooth ONLY interior shifts so shared junctions stay bit-exact across incident edges!
    for _ in range(smooth_passes):
        if n >= 3:
            vx_n = vx.copy()
            vy_n = vy.copy()
            vx_n[1:-1] = 0.25 * vx[:-2] + 0.50 * vx[1:-1] + 0.25 * vx[2:]
            vy_n[1:-1] = 0.25 * vy[:-2] + 0.50 * vy[1:-1] + 0.25 * vy[2:]
            vx, vy = vx_n, vy_n
    pts[:, 0] += vx
    pts[:, 1] += vy
    return pts


def _recenter_polyline_on_ridge(coords_xy, ridge_map, max_shift_px=2.0, n_samples=17, reg=0.08, smooth_passes=2):
    """Sub-pixel lateral shift of interior polyline vertices onto continuous ridge peak."""
    n = len(coords_xy)
    if n < 5 or max_shift_px <= 0:
        return coords_xy
    pts = np.asarray(coords_xy, dtype=np.float64)
    offsets = np.linspace(-max_shift_px, max_shift_px, n_samples)
    penalty = reg * (offsets / max_shift_px) ** 2

    k = 2
    idx_prev = np.maximum(0, np.arange(n) - k)
    idx_next = np.minimum(n - 1, np.arange(n) + k)
    tang = pts[idx_next] - pts[idx_prev]
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    valid_t = norms[:, 0] > 1e-6
    tang = np.divide(tang, np.maximum(norms, 1e-6))
    nx = -tang[:, 1]
    ny = tang[:, 0]

    sx = pts[:, 0:1] + nx[:, None] * offsets[None, :] - 0.5
    sy = pts[:, 1:2] + ny[:, None] * offsets[None, :] - 0.5
    vals = map_coordinates(ridge_map, [sy.ravel(), sx.ravel()], order=1, mode="nearest").reshape(n, n_samples)
    scores = vals - penalty[None, :]
    best_idx = np.argmax(scores, axis=1)

    raw_shift = offsets[best_idx].copy()
    step = offsets[1] - offsets[0]
    mid = (best_idx > 0) & (best_idx < n_samples - 1)
    mi = np.nonzero(mid)[0]
    if len(mi):
        bi = best_idx[mi]
        y_l = scores[mi, bi - 1]
        y_c = scores[mi, bi]
        y_r = scores[mi, bi + 1]
        denom = y_l - 2.0 * y_c + y_r
        safe_d = np.where(np.abs(denom) > 1e-6, denom, 1.0)
        delta = np.where(np.abs(denom) > 1e-6, 0.5 * (y_l - y_r) / safe_d, 0.0)
        raw_shift[mi] += np.clip(delta, -0.5, 0.5) * step

    taper = np.clip(np.minimum(np.arange(n), np.arange(n - 1, -1, -1)) / 3.0, 0.0, 1.0)
    shifts = np.where(valid_t, raw_shift * taper, 0.0)
    shifts[0] = 0.0
    shifts[-1] = 0.0

    for _ in range(smooth_passes):
        s_new = shifts.copy()
        s_new[1:-1] = 0.25 * shifts[:-2] + 0.50 * shifts[1:-1] + 0.25 * shifts[2:]
        s_new[0] = 0.0
        s_new[-1] = 0.0
        shifts = s_new

    out = pts.copy()
    out[:, 0] += shifts * nx
    out[:, 1] += shifts * ny
    return out


def _taubin_smooth(pts, passes=6, lam=0.5, mu=-0.53):
    """Zero-shrinkage Taubin smoothing keeping exact endpoints/junctions fixed."""
    if passes <= 0 or len(pts) < 4:
        return pts
    p = pts.copy()
    for _ in range(passes):
        nxt = p.copy()
        nxt[1:-1] = p[1:-1] + lam * (0.5 * (p[:-2] + p[2:]) - p[1:-1])
        p = nxt
        nxt = p.copy()
        nxt[1:-1] = p[1:-1] + mu * (0.5 * (p[:-2] + p[2:]) - p[1:-1])
        p = nxt
    return p


def _bridge_simplified_lines(
    lines,
    score_map,
    mpp,
    max_t_bridge_m=8.0,
    min_t_prob=0.11,
    max_t_angle_deg=42.0,
    max_mutual_bridge_m=15.0,
    min_mutual_prob=0.04,
    max_mutual_angle_deg=30.0,
    max_mutual_lat_m=1.8,
):
    """Exact-noded bridging operating directly on simplified LineStrings."""
    if not lines or (max_t_bridge_m <= 0 and max_mutual_bridge_m <= 0):
        return []

    def pkey(xy):
        return (round(xy[0], 3), round(xy[1], 3))

    deg = defaultdict(int)
    for ls in lines:
        c = ls.coords
        deg[pkey(c[0])] += 1
        deg[pkey(c[-1])] += 1

    lookback_px = max(3.0, 2.5 / mpp)
    endpoints = []
    for lid, ls in enumerate(lines):
        if ls.length < 1.5 / mpp:
            continue
        coords = np.asarray(ls.coords, dtype=np.float64)
        for at_start in (True, False):
            ep = coords[0] if at_start else coords[-1]
            if deg[pkey(ep)] != 1:
                continue
            d_in = min(ls.length * 0.8, lookback_px)
            pt_in = ls.interpolate(d_in if at_start else (ls.length - d_in))
            vec = np.array([ep[0] - pt_in.x, ep[1] - pt_in.y], dtype=np.float64)
            nrm = float(np.linalg.norm(vec))
            if nrm < 1e-3:
                continue
            endpoints.append((lid, ep.copy(), vec / nrm))

    if not endpoints:
        return []

    additions = []
    used_ep = set()
    used_pairs = set()

    if max_mutual_bridge_m > 0 and len(endpoints) >= 2:
        ep_xy = np.array([e[1] for e in endpoints], dtype=np.float64)
        ep_tree = cKDTree(ep_xy)
        max_m_px = max_mutual_bridge_m / mpp
        cos_m = np.cos(np.deg2rad(max_mutual_angle_deg))
        max_lat_px = max_mutual_lat_m / mpp

        cands = []
        for i, (lid1, xy1, t1) in enumerate(endpoints):
            for j in ep_tree.query_ball_point(xy1, max_m_px):
                if j <= i:
                    continue
                lid2, xy2, t2 = endpoints[j]
                if lid1 == lid2:
                    continue
                diff = xy2 - xy1
                dist = float(np.linalg.norm(diff))
                if dist < 1.5 or dist > max_m_px:
                    continue
                u = diff / dist
                c1 = float(np.dot(t1, u))
                c2 = float(np.dot(t2, -u))
                if c1 < cos_m or c2 < cos_m:
                    continue
                lat1 = abs(diff[0] * (-t1[1]) + diff[1] * t1[0])
                lat2 = abs((-diff[0]) * (-t2[1]) + (-diff[1]) * t2[0])
                if max(lat1, lat2) > max_lat_px:
                    continue
                n_samp = max(4, int(np.ceil(dist * 1.5)))
                ts = np.linspace(0.15, 0.85, n_samp)
                sx = xy1[0] + diff[0] * ts - 0.5
                sy = xy1[1] + diff[1] * ts - 0.5
                vals = map_coordinates(score_map, [sy, sx], order=1, mode="nearest")
                mean_p = float(vals.mean())
                if mean_p < min_mutual_prob:
                    continue
                rank = (mean_p + 0.15) * (0.5 * (c1 + c2)) / (1.0 + 0.12 * dist * mpp)
                cands.append((rank, i, j, lid1, lid2, xy1, xy2))

        cands.sort(key=lambda x: -x[0])
        for _, i, j, lid1, lid2, xy1, xy2 in cands:
            if i in used_ep or j in used_ep:
                continue
            key = (min(lid1, lid2), max(lid1, lid2))
            if key in used_pairs:
                continue
            used_ep.add(i)
            used_ep.add(j)
            used_pairs.add(key)
            additions.append(LineString([tuple(xy1), tuple(xy2)]))

    if max_t_bridge_m > 0:
        line_tree = shapely.STRtree(lines)
        max_t_px = max_t_bridge_m / mpp
        cos_t = np.cos(np.deg2rad(max_t_angle_deg))

        for i, (lid, xy, tang) in enumerate(endpoints):
            if i in used_ep:
                continue
            pt = Point(xy[0], xy[1])
            ray = LineString([tuple(xy), tuple(xy + tang * max_t_px)])
            cand_lids = line_tree.query(pt.buffer(max_t_px), predicate="intersects")
            best = None
            for tlid in cand_lids:
                if tlid == lid:
                    continue
                tls = lines[tlid]
                cands_xy = []
                tpt = tls.interpolate(tls.project(pt))
                cands_xy.append(np.array([tpt.x, tpt.y], dtype=np.float64))
                inter = ray.intersection(tls)
                if not inter.is_empty:
                    for gp in shapely.get_parts(inter):
                        if gp.geom_type == "Point":
                            cands_xy.append(np.array([gp.x, gp.y], dtype=np.float64))
                for txy in cands_xy:
                    diff = txy - xy
                    dist = float(np.linalg.norm(diff))
                    if dist < 1.5 or dist > max_t_px:
                        continue
                    u = diff / dist
                    cos_a = float(np.dot(tang, u))
                    if cos_a < cos_t:
                        continue
                    n_samp = max(4, int(np.ceil(dist * 1.5)))
                    ts = np.linspace(0.15, 0.85, n_samp)
                    sx = xy[0] + diff[0] * ts - 0.5
                    sy = xy[1] + diff[1] * ts - 0.5
                    vals = map_coordinates(score_map, [sy, sx], order=1, mode="nearest")
                    mean_p = float(vals.mean())
                    min_p = float(vals.min())
                    if mean_p < min_t_prob or min_p < 0.5 * min_t_prob:
                        continue
                    rank = mean_p * (0.5 + 0.5 * cos_a) / (1.0 + 0.15 * dist * mpp)
                    if best is None or rank > best[0]:
                        best = (rank, int(tlid), txy)

            if best is not None:
                _, tlid, txy = best
                key = (min(lid, tlid), max(lid, tlid))
                if key in used_pairs:
                    continue
                used_pairs.add(key)
                additions.append(LineString([tuple(xy), tuple(txy)]))

    return additions


def vectorize_mosaic_v2(
    pm,
    pr,
    valid_mask,
    mpp,
    ridge_alpha=0.25,
    t_hi=0.45,
    t_lo=0.22,
    close_radius=0,
    prio_alpha=1.0,
    edt_tie=0.04,
    smooth_sigma=0.6,
    recenter_max_px=2.0,
    taubin_passes=6,
    simplify_px=0.80,
    min_comp_m=14.0,
    min_spur_m=5.0,
    max_t_bridge_m=8.0,
    min_t_prob=0.11,
    max_mutual_bridge_m=15.0,
    min_mutual_prob=0.04,
    shift_dx_px=0.0,
    shift_dy_px=0.0,
    crest_frac=0.0,
    crest_k=15,
    geom4=None,
    snap_alpha=0.0,
    snap_junc=True,
    prune_rungs=False,
    min_border_comp_m=None,
    orient_bridge=False,
):
    """High-precision global mosaic vectorization with ridge-crest priority thinning, Eikonal snapping & Taubin smoothing."""
    assert pm.shape == valid_mask.shape and pr.shape == valid_mask.shape
    sc = np.where(valid_mask, (1.0 - ridge_alpha) * pm + ridge_alpha * pr, 0.0).astype(np.float32)

    seeds = sc >= t_hi
    if not seeds.any():
        return MultiLineString([])
    if t_lo < t_hi:
        fg = binary_propagation(seeds, structure=CONN8, mask=(sc >= t_lo))
    else:
        fg = seeds

    if close_radius > 0:
        fg = binary_closing(fg, structure=disk(close_radius)) & valid_mask

    if crest_frac > 0.0:
        lmax = maximum_filter(pr, size=crest_k)
        fg_c = fg & (pr >= (float(crest_frac) * np.maximum(lmax, 0.10)))
        if fg_c.any():
            fg = fg_c

    prio = (1.0 - prio_alpha) * pm + prio_alpha * pr
    skel = priority_thin(fg, prio, edt_tie=edt_tie, smooth_sigma=smooth_sigma)

    min_comp_px = max(2, int(round(min_comp_m / mpp)))
    comp_labels, n_comp = label(skel, structure=CONN8)
    counts = np.bincount(comp_labels.ravel())
    keep = counts >= min_comp_px
    if min_border_comp_m is not None and n_comp > 0:
        border = binary_dilation(~valid_mask, structure=CONN8, iterations=4) & valid_mask
        border[:4, :] = True; border[-4:, :] = True; border[:, :4] = True; border[:, -4:] = True
        min_b_px = max(2, int(round(min_border_comp_m / mpp)))
        for tid in np.unique(comp_labels[skel & border]):
            if tid > 0 and counts[tid] >= min_b_px:
                keep[tid] = True
    keep[0] = False
    skel = keep[comp_labels]
    if not skel.any():
        return MultiLineString([])

    res = _skeleton_to_polylines(skel)
    if not res:
        return MultiLineString([])
    paths, adj = res
    paths = _prune_spurs(paths, adj, min_spur_m / mpp)
    if prune_rungs and geom4 is not None:
        paths = _prune_cross_rungs(paths, geom4, mpp)
    if not paths:
        return MultiLineString([])

    ridge_guide = np.where(valid_mask, 0.20 * pm + 0.80 * pr, 0.0).astype(np.float32)
    lines = []
    for p in paths:
        if len(p) < 2:
            continue
        coords = np.array([(c + 0.5, r + 0.5) for r, c in p], dtype=np.float64)
        if snap_alpha > 0.0 and geom4 is not None:
            coords = _snap_polyline_eikonal(coords, geom4[2], geom4[3], mpp, alpha=snap_alpha, snap_junc=snap_junc)
        if recenter_max_px > 0:
            coords = _recenter_polyline_on_ridge(coords, ridge_guide, max_shift_px=recenter_max_px)
        if taubin_passes > 0:
            coords = _taubin_smooth(coords, passes=taubin_passes)
        ls = LineString(coords)
        if simplify_px > 0:
            ls = ls.simplify(simplify_px)
        if ls.length > 0:
            lines.append(ls)

    if not lines:
        return MultiLineString([])

    bridges = _bridge_simplified_lines(
        lines, sc, mpp,
        max_t_bridge_m=max_t_bridge_m,
        min_t_prob=min_t_prob,
        max_mutual_bridge_m=max_mutual_bridge_m,
        min_mutual_prob=min_mutual_prob,
    )
    if orient_bridge and geom4 is not None:
        extra = _bridge_simplified_lines(
            lines + bridges, sc, mpp,
            max_t_bridge_m=13.0, min_t_prob=0.04,
            max_mutual_bridge_m=20.0, min_mutual_prob=0.015,
        )
        s2_m, c2_m = geom4[0], geom4[1]
        for b in extra:
            c = np.asarray(b.coords)
            d = c[-1] - c[0]
            dist = float(np.hypot(d[0], d[1]))
            if dist < 1.5:
                continue
            ux, uy = d[0] / dist, d[1] / dist
            u_s2, u_c2 = 2.0 * ux * uy, ux * ux - uy * uy
            ts = np.linspace(0.15, 0.85, max(5, int(dist * 1.5)))
            sx = c[0, 0] + d[0] * ts - 0.5
            sy = c[0, 1] + d[1] * ts - 0.5
            s2 = map_coordinates(s2_m, [sy, sx], order=1, mode="nearest")
            c2 = map_coordinates(c2_m, [sy, sx], order=1, mode="nearest")
            if float((s2 * u_s2 + c2 * u_c2).mean()) >= 0.55:
                bridges.append(b)
    lines.extend(bridges)

    merged = shapely.line_merge(shapely.union_all(lines))
    parts = [g for g in shapely.get_parts(merged) if g.geom_type == "LineString" and g.length > 0]
    mls = MultiLineString(parts)
    if (shift_dx_px != 0.0 or shift_dy_px != 0.0) and not mls.is_empty:
        mls = shapely.transform(mls, lambda xy: xy + np.array([shift_dx_px, shift_dy_px]))
    return mls


def vectorize_mosaic(
    score_map,
    valid_mask,
    mpp,
    t_hi=0.35,
    t_lo=0.22,
    close_radius=1,
    min_comp_m=10.0,
    min_spur_m=3.0,
    max_bridge_m=6.0,
    min_bridge_prob=0.14,
    simplify_px=0.6,
):
    """Backwards-compatible single-score-map entry point (uses priority thinning on score_map)."""
    return vectorize_mosaic_v2(
        pm=score_map,
        pr=score_map,
        valid_mask=valid_mask,
        mpp=mpp,
        ridge_alpha=0.0,
        t_hi=t_hi,
        t_lo=t_lo,
        close_radius=close_radius,
        prio_alpha=1.0,
        recenter_max_px=1.5,
        taubin_passes=6,
        simplify_px=simplify_px,
        min_comp_m=min_comp_m,
        min_spur_m=min_spur_m,
        max_t_bridge_m=max_bridge_m,
        min_t_prob=min_bridge_prob,
        max_mutual_bridge_m=max_bridge_m * 1.8 if max_bridge_m > 0 else 0.0,
        min_mutual_prob=max(0.03, min_bridge_prob * 0.35),
    )


def clip_mosaic_to_tiles(global_geom, tiles, max_vertices=4096):
    """Clip global mosaic MultiLineString to every tile's exact [0, 256] box -> {ID: wkt}."""
    out = {}
    if global_geom.is_empty:
        for t in tiles:
            out[t["ID"]] = "MULTILINESTRING EMPTY"
        return out

    geoms = list(global_geom.geoms)
    tree = shapely.STRtree(geoms)

    for t in tiles:
        ox, oy = float(t["ox"]), float(t["oy"])
        tile_box = shapely.box(ox, oy, ox + 256.0, oy + 256.0)
        cand_idx = tree.query(tile_box, predicate="intersects")
        if len(cand_idx) == 0:
            out[t["ID"]] = "MULTILINESTRING EMPTY"
            continue

        local_lines = []
        for idx in cand_idx:
            clipped = shapely.clip_by_rect(geoms[idx], ox, oy, ox + 256.0, oy + 256.0)
            if clipped.is_empty:
                continue
            for part in shapely.get_parts(clipped):
                if part.geom_type == "LineString" and part.length > 1e-4:
                    coords = np.asarray(part.coords, dtype=np.float64)
                    coords[:, 0] = np.clip(coords[:, 0] - ox, 0.0, 256.0)
                    coords[:, 1] = np.clip(coords[:, 1] - oy, 0.0, 256.0)
                    ls = shapely.remove_repeated_points(LineString(coords), tolerance=1e-4)
                    if ls.length > 1e-4 and len(ls.coords) >= 2:
                        local_lines.append(ls)

        if not local_lines:
            out[t["ID"]] = "MULTILINESTRING EMPTY"
            continue

        total_v = sum(len(l.coords) for l in local_lines)
        if total_v > max_vertices:
            kept, rem = [], max_vertices
            for l in sorted(local_lines, key=lambda g: -g.length):
                n = len(l.coords)
                if n <= rem:
                    kept.append(l)
                    rem -= n
            local_lines = kept

        mls = MultiLineString(local_lines)
        wkt = shapely.to_wkt(mls, rounding_precision=3)
        out[t["ID"]] = wkt
    return out
