"""Fast parallel local evaluation harness matching audit/metrics.py exactly.

Computes:
- Exact 1.0m buffered micro-F1 (Precision, Recall, F1)
- Local APLS proxy & Local TOPO F1 proxy (exact audit/metrics.py algorithm)
- Composite = 0.50 * F1 + 0.30 * APLS + 0.20 * TOPO
- Per-city breakdown (freetown, dandora, khayamandi)
- Empty-tile false road length (m/empty tile) & completely-missed positive tiles
"""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, maximum_bipartite_matching
from scipy.spatial import cKDTree, distance
from shapely.geometry import LineString

SIZE = 256
TOLERANCE_M = 1.0
CONTROL_SPACING_M = 3.0
TOPO_RADIUS_M = 20.0


def _parts(geometry):
    if geometry is None or geometry.is_empty:
        return []
    return [g for g in shapely.get_parts(geometry) if g.geom_type == "LineString" and g.length > 0]


def _raster_1px(geometry):
    mask = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(mask)
    for line in _parts(geometry):
        coords = [(min(SIZE - 1, max(0, x)), min(SIZE - 1, max(0, y))) for x, y in line.coords]
        draw.line(coords, width=1, fill=1)
    return np.asarray(mask, dtype=np.uint8)


def _match_points(a, b, radius):
    if not len(a) or not len(b):
        return 0
    allowed = csr_matrix(distance.cdist(a, b) <= radius)
    return int((maximum_bipartite_matching(allowed, perm_type="column") >= 0).sum())


class _Graph:
    def __init__(self, geometry, scale):
        noded = shapely.set_precision(geometry, 1e-5)
        lines = _parts(shapely.line_merge(shapely.union_all(_parts(noded)))) if not noded.is_empty else []
        nodes, edges = {}, {}
        for line in lines:
            metres = shapely.transform(line, lambda xy: xy * scale)
            n_seg = max(3 if line.is_closed else 2, int(np.ceil(metres.length / CONTROL_SPACING_M)))
            steps = np.linspace(0, metres.length, n_seg + 1)
            positions = shapely.line_interpolate_point(metres, steps)
            indices = [nodes.setdefault(tuple(round(v, 8) for v in p.coords[0]), len(nodes))
                       for p in positions]
            for a, b, start, end in zip(indices, indices[1:], steps, steps[1:]):
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                w = float(end - start)
                if key not in edges or w < edges[key]:
                    edges[key] = w
        self.xy = np.array(list(nodes), dtype=float).reshape(-1, 2)
        self.edges = np.array(list(edges), dtype=int).reshape(-1, 2)
        self.edge_lengths = np.array(list(edges.values()), dtype=float)
        if len(self.edges):
            a, b = self.edges.T
            self.adjacency = csr_matrix((self.edge_lengths, (a, b)), shape=(len(nodes), len(nodes)))
            self.distances = dijkstra(self.adjacency, directed=False)
            self.segments = [LineString(self.xy[[u, v]]) for u, v in self.edges]
            self.tree = shapely.STRtree(self.segments)
        else:
            self.adjacency = csr_matrix((0, 0))
            self.distances = np.empty((0, 0))
            self.segments = []
            self.tree = None

    def project(self, coordinates, radius):
        ids = np.full(len(coordinates), -1, dtype=int)
        fraction = np.zeros(len(coordinates))
        if self.segments and len(coordinates):
            (src, edge), _ = self.tree.query_nearest(
                shapely.points(coordinates), max_distance=radius, return_distance=True, all_matches=False
            )
            ids[src] = edge
            start = self.xy[self.edges[edge, 0]]
            vec = self.xy[self.edges[edge, 1]] - start
            denom = np.maximum((vec ** 2).sum(1), 1e-12)
            fraction[src] = np.clip(((coordinates[src] - start) * vec).sum(1) / denom, 0, 1)
        return ids, fraction

    def path_distances(self, edge, fraction):
        res = np.full((len(edge), len(edge)), np.inf)
        keep = np.flatnonzero(edge >= 0)
        if not len(keep):
            return res
        edge, fraction = edge[keep], fraction[keep]
        ends = self.edges[edge]
        offsets = np.c_[fraction, 1 - fraction] * self.edge_lengths[edge, None]
        mat = np.full((len(edge), len(edge)), np.inf)
        for l, r in ((0, 0), (0, 1), (1, 0), (1, 1)):
            mat = np.minimum(mat, self.distances[np.ix_(ends[:, l], ends[:, r])]
                             + offsets[:, l, None] + offsets[None, :, r])
        direct = np.abs(offsets[:, 0, None] - offsets[None, :, 0])
        mat = np.where(edge[:, None] == edge[None, :], np.minimum(mat, direct), mat)
        res[np.ix_(keep, keep)] = mat
        return res

    def reachable(self, edge, fraction):
        ends = self.edges[edge]
        offsets = np.array([fraction, 1 - fraction]) * self.edge_lengths[edge]
        return (self.distances[ends] + offsets[:, None]).min(0) <= TOPO_RADIUS_M


def _path_sim(src, tgt):
    valid = np.triu(np.isfinite(src.distances) & (src.distances > 1e-7), k=1)
    if not valid.any():
        return None
    snapped = tgt.path_distances(*tgt.project(src.xy, TOLERANCE_M))
    return float(1.0 - np.minimum(np.abs(snapped[valid] - src.distances[valid]) / src.distances[valid], 1.0).mean())


def _reach_counts(src, tgt):
    eids, fracs = tgt.project(src.xy, TOLERANCE_M)
    matched = actual = proposed = 0
    cnt = len(src.xy)
    if cnt == 0:
        return 0, 0
    for i in np.unique(np.linspace(0, cnt - 1, min(16, cnt), dtype=int)):
        act_pts = src.xy[src.distances[i] <= TOPO_RADIUS_M]
        actual += len(act_pts)
        if eids[i] >= 0:
            prop_pts = tgt.xy[tgt.reachable(eids[i], fracs[i])]
            proposed += len(prop_pts)
            matched += _match_points(act_pts, prop_pts, TOLERANCE_M)
    return matched, actual + proposed


def _score_one(job):
    tid, city, scale, ref_wkt, pred_wkt, compute_graph = job
    ref = shapely.from_wkt(ref_wkt)
    pred = shapely.from_wkt(pred_wkt)
    ref_px = np.argwhere(_raster_1px(ref))
    pred_px = np.argwhere(_raster_1px(pred))
    mp = mr = 0
    if len(ref_px) and len(pred_px):
        mp = int((cKDTree(ref_px).query(pred_px)[0] * scale <= TOLERANCE_M).sum())
        mr = int((cKDTree(pred_px).query(ref_px)[0] * scale <= TOLERANCE_M).sum())

    apls = topo = None
    if compute_graph and (not ref.is_empty or not pred.is_empty):
        rg, pg = _Graph(ref, scale), _Graph(pred, scale)
        fwd = _path_sim(rg, pg)
        rev = _path_sim(pg, rg)
        if fwd is not None:
            r_val = rev or 0.0
            apls = (2 * fwd * r_val / (fwd + r_val)) if (fwd + r_val) > 0 else 0.0
        a, b = _reach_counts(rg, pg)
        c, d = _reach_counts(pg, rg)
        topo = (2 * (a + c) / (b + d)) if (b + d) > 0 else None

    return {
        "ID": tid, "city": city, "mp": mp, "p": len(pred_px), "mr": mr, "r": len(ref_px),
        "apls": apls, "topo": topo,
        "ref_empty": ref.is_empty, "pred_empty": pred.is_empty,
        "pred_len_m": float(pred.length * scale), "ref_len_m": float(ref.length * scale),
    }


def _agg(rows):
    mp = sum(r["mp"] for r in rows)
    p = sum(r["p"] for r in rows)
    mr = sum(r["mr"] for r in rows)
    ref = sum(r["r"] for r in rows)
    prec = mp / max(1, p)
    rec = mr / max(1, ref)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    apls_v = [r["apls"] for r in rows if r["apls"] is not None]
    topo_v = [r["topo"] for r in rows if r["topo"] is not None]
    apls = float(np.mean(apls_v)) if apls_v else 0.0
    topo = float(np.mean(topo_v)) if topo_v else 0.0
    comp = 0.50 * f1 + 0.30 * apls + 0.20 * topo
    empties = [r for r in rows if r["ref_empty"]]
    pos = [r for r in rows if not r["ref_empty"]]
    return {
        "n": len(rows),
        "f1": f1, "precision": prec, "recall": rec,
        "apls": apls, "topo": topo, "composite": comp,
        "empty_fp_m_per_tile": float(np.mean([r["pred_len_m"] for r in empties])) if empties else 0.0,
        "missed_pos_tiles": sum(1 for r in pos if r["pred_empty"]),
        "total_ref_km": sum(r["ref_len_m"] for r in rows) / 1000.0,
        "total_pred_km": sum(r["pred_len_m"] for r in rows) / 1000.0,
    }


def evaluate_predictions(val_rows, truth_by_id, pred_by_id, workers=8, compute_graph=True):
    jobs = [
        (r["ID"], r["city"], float(r["metres_per_pixel"]), truth_by_id[r["ID"]], pred_by_id[r["ID"]], compute_graph)
        for r in val_rows
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(_score_one, jobs, chunksize=16))
    else:
        res = [_score_one(j) for j in jobs]

    out = {"overall": _agg(res), "by_city": {}}
    by_c = defaultdict(list)
    for r in res:
        by_c[r["city"]].append(r)
    for c, sub in sorted(by_c.items()):
        out["by_city"][c] = _agg(sub)
    return out
