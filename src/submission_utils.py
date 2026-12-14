"""Zindi HOTOSM submission vectorization wrapper and strict schema/geometry verifier."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely

from mosaics import load_test_rows
from vectorize import vectorize_mosaic_v2


def vectorize_city_mosaic(pm, pr, mosaic, city_params, max_bridge_m=20.0, snap_alpha=0.0, geom4=None):
    """Run global mosaic vectorization using calibrated per-city parameters."""
    kw = dict(
        ridge_alpha=0.0,
        t_hi=0.64,
        t_lo=0.30,
        close_radius=0,
        prio_alpha=1.0,
        recenter_max_px=2.0,
        taubin_passes=6,
        simplify_px=0.80,
        min_comp_m=10.0,
        min_spur_m=3.0,
        max_t_bridge_m=max_bridge_m,
        min_t_prob=0.06,
        max_mutual_bridge_m=15.0,
        min_mutual_prob=0.04,
        geom4=geom4,
        snap_alpha=snap_alpha,
        snap_junc=True,
        prune_rungs=False,
    )
    if city_params and mosaic["city"] in city_params:
        kw.update(city_params[mosaic["city"]])
    return vectorize_mosaic_v2(pm, pr, mosaic["valid"], mosaic["mpp"], **kw)


def verify_and_write_submission(sample_csv, pred_by_id, out_csv, test_spatial_csv=None):
    """Verify every Zindi submission invariant and write CSV atomically."""
    with Path(sample_csv).open(newline="") as fp:
        template = list(csv.DictReader(fp))
    assert len(template) == 4548, f"Expected 4548 rows, got {len(template)}"
    assert set(pred_by_id.keys()) == {r["ID"] for r in template}, "ID mismatch with SampleSubmission.csv!"

    empty_count = 0
    max_verts = 0
    total_len_px = 0.0
    out_rows = []
    for r in template:
        tid = r["ID"]
        wkt = pred_by_id[tid]
        g = shapely.from_wkt(wkt)
        assert g.is_valid, f"Invalid WKT geometry for {tid}"
        if g.is_empty:
            wkt = "MULTILINESTRING EMPTY"
            empty_count += 1
        else:
            coords = shapely.get_coordinates(g)
            assert (coords >= -1e-6).all() and (coords <= 256.0 + 1e-6).all(), f"Coordinates out of [0,256] for {tid}"
            nv = len(coords)
            assert nv <= 4096, f"Vertex count {nv} > 4096 for {tid}"
            max_verts = max(max_verts, nv)
            total_len_px += float(g.length)
        out_rows.append({"ID": tid, "geometry": wkt, "metres_per_pixel": ""})

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp")
    with tmp.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["ID", "geometry", "metres_per_pixel"], lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    tmp.replace(out_csv)

    sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    report = {
        "file": str(out_csv),
        "sha256": sha,
        "rows": len(out_rows),
        "empty_tiles": empty_count,
        "non_empty_tiles": len(out_rows) - empty_count,
        "max_vertices": max_verts,
        "total_length_px": round(total_len_px, 1),
    }
    if test_spatial_csv is not None:
        by_city = {}
        for r in load_test_rows(test_spatial_csv):
            c = r["city"]
            g = shapely.from_wkt(pred_by_id[r["ID"]])
            d = by_city.setdefault(c, {"tiles": 0, "empty": 0, "km": 0.0})
            d["tiles"] += 1
            if g.is_empty:
                d["empty"] += 1
            else:
                d["km"] += float(g.length) * float(r["metres_per_pixel"]) / 1000.0
        for d in by_city.values():
            d["km"] = round(d["km"], 2)
        report["by_city"] = by_city
    print("VERIFIED SUBMISSION:", json.dumps(report, indent=2), flush=True)
    return report
