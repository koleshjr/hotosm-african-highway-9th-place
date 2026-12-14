"""Reproduce our exact 9th-place (0.62768 LB) v13 5-Champion CoANet-32ch Super-Ensemble submission.

Blends the continuous Test probability mosaics of all 5 orthogonal 100%-data CoANet-24/32ch champions
(82% total weight) + sharp 5-fold anchor (18% total weight), runs global C priority-ordered ridge-crest
thinning + Taubin smoothing + gap bridging across all 28 seamless Test mosaics, clips strictly to [0, 256]
in exact SampleSubmission.csv order, and verifies every Zindi schema & geometry invariant.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mosaics import build_mosaics, load_test_rows
from submission_utils import vectorize_city_mosaic, verify_and_write_submission
from vectorize import clip_mosaic_to_tiles

# Exact 9th-place v13 ensemble weights (82% 5x 100%-data CoANet champions + 18% sharp anchor)
V13_COMPONENTS = [
    ("sat7b_full",   "w20_full100_sat7b_r64_sharp", 0.22),
    ("d2g_2x",       "w21_full100_d2g_512_1008_2x", 0.18),
    ("d2g_768",      "w20_full100_d2g_768_1008",    0.16),
    ("c2h_768",      "w20_full100_c2h_768_1024",    0.16),
    ("sam2l_768",    "w20_full100_sam2l_768_1024",  0.10),
    ("anchor_v10",   "anchor_v10",                  0.11),
    ("anchor_w19_5f","anchor_w19_5f",               0.07),
]


def blend_mosaic_v13(cid, maps_root):
    pm = pr = None
    w_tot = 0.0
    for name, subdir, w in V13_COMPONENTS:
        p = Path(maps_root) / subdir / f"comp_{cid:03d}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            m = z["mask"].astype(np.float32) / 255.0
            r = z["ridge"].astype(np.float32) / 255.0
        if pm is None:
            pm, pr = w * m, w * r
        else:
            pm += w * m
            pr += w * r
        w_tot += w
    assert pm is not None and w_tot > 0, f"No probability maps found for comp_{cid:03d} in {maps_root}"
    return (pm / w_tot).astype(np.float32), (pr / w_tot).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="Reproduce exact 9th-place (0.62768 LB) v13 submission CSV")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with images/ and SampleSubmission.csv")
    p.add_argument("--maps-root", type=Path, default=REPO_ROOT / "inference/ensemble_maps")
    p.add_argument("--test-csv", type=Path, default=REPO_ROOT / "inference/test_spatial.csv")
    p.add_argument("--city-params", type=Path, default=REPO_ROOT / "inference/city_params.json")
    p.add_argument("--out-csv", type=Path, default=REPO_ROOT / "outputs/submission_v13_9th_place.csv")
    args = p.parse_args()

    img_dir = args.data_dir / "images"
    sample_csv = args.data_dir / "SampleSubmission.csv"
    test_rows = load_test_rows(args.test_csv)
    test_ms = build_mosaics(test_rows, img_dir, truth_by_id=None, connectivity=4)

    cp = json.loads(args.city_params.read_text())
    cp["freetown"].update(t_hi=0.64, t_lo=0.30, ridge_alpha=0.0)
    cp["dandora"].update(t_hi=0.48, t_lo=0.22, ridge_alpha=0.0)
    cp["khayamandi"].update(t_hi=0.54, t_lo=0.24, ridge_alpha=0.0)

    print(f"=== Running 9th-Place v13 Global Mosaic Vectorization across {len(test_ms)} Test Mosaics ===", flush=True)
    test_preds = {}
    for m in test_ms:
        cid = m["comp_id"]
        pm, pr = blend_mosaic_v13(cid, args.maps_root)
        mls = vectorize_city_mosaic(pm, pr, m, cp, max_bridge_m=20.0, snap_alpha=0.0)
        test_preds.update(clip_mosaic_to_tiles(mls, m["tiles"]))

    verify_and_write_submission(sample_csv, test_preds, args.out_csv, test_spatial_csv=args.test_csv)


if __name__ == "__main__":
    main()
