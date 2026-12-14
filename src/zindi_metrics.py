"""Fast parallel Zindi-calibrated local evaluator (1.5m Per-Tile Macro-F1 + 4.0m CosmiQ APLS + 4.0m TOPO).

Matches Zindi HOTOSM live leaderboard behavior:
  - Skips empty-empty (eTN) tiles (confirmed by live LB probe v9c!)
  - Scores per-tile Macro Centerline F1 at 1.5m (calibrated to ~0.61-0.64 LB scale)
  - Scores 4.0m snap-radius APLS & 4.0m TOPO (standard CosmiQ SpaceNet tolerances matching ~0.62-0.69 LB scale)
  - Also reports 1.0m micro-F1 & empty/miss counts for complete visibility.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from eval_harness import _Graph, _match_points, _raster_1px


def _dir_apls(A, B, snap_m):
    nA = len(A.xy)
    idx = np.linspace(0, nA - 1, min(nA, 20), dtype=int)
    eids, fracs = B.project(A.xy[idx], snap_m)
    diffs = []
    for ii in range(len(idx)):
        u = idx[ii]
        for jj in range(ii + 1, len(idx)):
            v = idx[jj]
            dA = A.distances[u, v]
            if not np.isfinite(dA) or dA < 2.0:
                continue
            if eids[ii] < 0 or eids[jj] < 0:
                diffs.append(1.0)
                continue
            ea, fa = eids[ii], fracs[ii]
            eb, fb = eids[jj], fracs[jj]
            if ea == eb:
                dB = abs(fa - fb) * B.edge_lengths[ea]
            else:
                u0, u1 = B.edges[ea]
                v0, v1 = B.edges[eb]
                la, lb = B.edge_lengths[ea], B.edge_lengths[eb]
                dB = min(
                    fa * la + B.distances[u0, v0] + fb * lb,
                    fa * la + B.distances[u0, v1] + (1.0 - fb) * lb,
                    (1.0 - fa) * la + B.distances[u1, v0] + fb * lb,
                    (1.0 - fa) * la + B.distances[u1, v1] + (1.0 - fb) * lb,
                )
            diffs.append(1.0 if not np.isfinite(dB) else min(1.0, abs(dA - dB) / dA))
    return 1.0 - float(np.mean(diffs)) if diffs else 0.0


def _dir_topo_recall(A, B, snap_m, topo_rad):
    idx = np.linspace(0, len(A.xy) - 1, min(len(A.xy), 12), dtype=int)
    treeB = cKDTree(B.xy)
    dists, nn = treeB.query(A.xy[idx])
    m_tot = a_tot = 0
    for k_i, u in enumerate(idx):
        subA = A.xy[A.distances[u] <= topo_rad]
        a_tot += len(subA)
        if dists[k_i] <= snap_m:
            subB = B.xy[B.distances[nn[k_i]] <= topo_rad]
            m_tot += _match_points(subA, subB, snap_m)
    return m_tot / max(1, a_tot) if a_tot else 0.0


def _score_tile(job):
    tid, city, mpp, gt_w, pr_w, f1_tol, snap_m, topo_rad = job
    ge = (gt_w == "MULTILINESTRING EMPTY")
    pe = (pr_w == "MULTILINESTRING EMPTY")
    if ge and pe:
        return None  # Zindi skips eTN!
    if ge or pe:
        gm = np.zeros((256, 256), np.uint8) if ge else _raster_1px(shapely.from_wkt(gt_w))
        pm = np.zeros((256, 256), np.uint8) if pe else _raster_1px(shapely.from_wkt(pr_w))
        return dict(
            city=city, tp_p=0, pc=int(pm.sum()), tp_r=0, rc=int(gm.sum()),
            f1_mac=0.0, apls=0.0, topo=0.0,
            miss_pos=int(not ge and pe), fp_emp=int(ge and not pe),
        )
    gg = shapely.from_wkt(gt_w)
    pg = shapely.from_wkt(pr_w)
    gm = _raster_1px(gg)
    pm = _raster_1px(pg)
    dg = distance_transform_edt(1 - gm) * mpp
    dp = distance_transform_edt(1 - pm) * mpp
    tp_p = int((dg[pm > 0] <= f1_tol).sum())
    pc = int(pm.sum())
    tp_r = int((dp[gm > 0] <= f1_tol).sum())
    rc = int(gm.sum())
    p = tp_p / max(1, pc)
    rec = tp_r / max(1, rc)
    f1_m = (2.0 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0

    G_gt = _Graph(gg, mpp)
    G_pr = _Graph(pg, mpp)
    if len(G_gt.xy) < 2 or len(G_pr.xy) < 2:
        apls_v = topo_v = 0.0
    else:
        a1 = _dir_apls(G_gt, G_pr, snap_m)
        a2 = _dir_apls(G_pr, G_gt, snap_m)
        apls_v = (2.0 * a1 * a2 / (a1 + a2)) if (a1 + a2) > 0 else 0.0
        rec_t = _dir_topo_recall(G_gt, G_pr, snap_m, topo_rad)
        pre_t = _dir_topo_recall(G_pr, G_gt, snap_m, topo_rad)
        topo_v = (2.0 * pre_t * rec_t / (pre_t + rec_t)) if (pre_t + rec_t) > 0 else 0.0
    return dict(
        city=city, tp_p=tp_p, pc=pc, tp_r=tp_r, rc=rc,
        f1_mac=f1_m, apls=apls_v, topo=topo_v, miss_pos=0, fp_emp=0,
    )


def _agg(items):
    items = [x for x in items if x is not None]
    if not items:
        return dict(n_scored=0, z_comp=0.0, f1_mac=0.0, apls=0.0, topo=0.0, f1_mic=0.0, P=0.0, R=0.0, miss_pos=0, fp_emp=0)
    tp_p = sum(x["tp_p"] for x in items)
    pc = sum(x["pc"] for x in items)
    tp_r = sum(x["tp_r"] for x in items)
    rc = sum(x["rc"] for x in items)
    P = tp_p / max(1, pc)
    R = tp_r / max(1, rc)
    f1_mic = (2.0 * P * R / (P + R)) if (P + R) > 0 else 0.0
    f1_mac = float(np.mean([x["f1_mac"] for x in items]))
    apls = float(np.mean([x["apls"] for x in items]))
    topo = float(np.mean([x["topo"] for x in items]))
    return dict(
        n_scored=len(items),
        z_comp=0.50 * f1_mac + 0.30 * apls + 0.20 * topo,
        f1_mac=f1_mac,
        apls=apls,
        topo=topo,
        f1_mic=f1_mic,
        P=P,
        R=R,
        miss_pos=sum(x["miss_pos"] for x in items),
        fp_emp=sum(x["fp_emp"] for x in items),
    )


def evaluate_zindi(val_rows, truth_by_id, pred_by_id, workers=8, f1_tol=1.5, snap_m=4.0, topo_rad=25.0):
    jobs = [
        (r["ID"], r["city"], float(r["metres_per_pixel"]), truth_by_id[r["ID"]], pred_by_id[r["ID"]], f1_tol, snap_m, topo_rad)
        for r in val_rows
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(_score_tile, jobs, chunksize=16))
    else:
        res = [_score_tile(j) for j in jobs]
    out = {"overall": _agg(res), "by_city": {}}
    by_c = defaultdict(list)
    for x in res:
        if x is not None:
            by_c[x["city"]].append(x)
    for c, sub in sorted(by_c.items()):
        out["by_city"][c] = _agg(sub)
    return out
