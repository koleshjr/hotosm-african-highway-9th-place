"""Download & convert public HuggingFace DeepGlobe Roads (6,226 Thailand/India/Indonesia 0.5m/px scenes)
into 1024x1024 0.30m/px zero-leakage VHR centerline .npz mosaics compatible with train_mosaic.py --spacenet-dir.

Downloads datasetdg.zip directly via huggingface_hub (immune to datasets imagefolder label errors).
Strictly zero competition geography (DeepGlobe is Thailand, India, Indonesia).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zipfile
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import thin

DIST_SCALE = 20.0
SRC_MPP = 0.50
DST_MPP = 0.30


def _process_zip_pair(args):
    idx, zip_path, sat_name, msk_name, out_dir = args
    out_p = out_dir / f"DG_{idx:05d}.npz"
    if out_p.exists():
        return 1
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            sat_bytes = zf.read(sat_name)
            msk_bytes = zf.read(msk_name)
        bgr = cv2.imdecode(np.frombuffer(sat_bytes, np.uint8), cv2.IMREAD_COLOR)
        msk = cv2.imdecode(np.frombuffer(msk_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        if bgr is None or msk is None:
            return 0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask_bin = msk > 127
        if float(mask_bin.mean()) < 0.004:
            return 0
        # Upsample 0.50 m/px -> 1024x1024 crop at 0.30 m/px (exact competition GSD!)
        h, w = rgb.shape[:2]
        crop = min(h, w, int(round(1024 * (DST_MPP / SRC_MPP))))
        best_r0, best_c0, best_sum = (h - crop) // 2, (w - crop) // 2, -1
        for r0 in (0, max(0, (h - crop) // 2), max(0, h - crop)):
            for c0 in (0, max(0, (w - crop) // 2), max(0, w - crop)):
                s = int(mask_bin[r0:r0 + crop, c0:c0 + crop].sum())
                if s > best_sum:
                    best_sum, best_r0, best_c0 = s, r0, c0
        if best_sum < 800:
            return 0
        rgb_c = cv2.resize(rgb[best_r0:best_r0 + crop, best_c0:best_c0 + crop], (1024, 1024), interpolation=cv2.INTER_LINEAR)
        m_c = cv2.resize(mask_bin[best_r0:best_r0 + crop, best_c0:best_c0 + crop].astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST) > 0
        skel = thin(m_c)
        if not skel.any():
            return 0
        dm = distance_transform_edt(~skel).astype(np.float32) * DST_MPP
        dist_q = np.clip(np.rint(dm * DIST_SCALE), 0, 255).astype(np.uint8)
        valid = np.ones((1024, 1024), dtype=bool)
        np.savez_compressed(out_p, rgb=rgb_c, valid=valid, dist_q=dist_q)
        return 1
    except Exception:
        return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-scenes", type=int, default=3500)
    p.add_argument("--repo", type=str, default="k4nnguyen/deepglobe-roads")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    print(f"=== Downloading DeepGlobe Roads archive from {args.repo} ===", flush=True)
    zip_path = hf_hub_download(repo_id=args.repo, filename="datasetdg.zip", repo_type="dataset")
    print(f"Downloaded {zip_path}", flush=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    sats = {}
    msks = {}
    for n in names:
        bn = Path(n).name
        if bn.startswith("._") or n.endswith("/"):
            continue
        low = bn.lower()
        if "_sat." in low:
            key = bn.split("_sat.")[0]
            sats[key] = n
        elif "_mask." in low:
            key = bn.split("_mask.")[0]
            msks[key] = n
    keys = sorted(set(sats) & set(msks))
    print(f"Matched {len(keys)} DeepGlobe (sat, mask) pairs inside zip (taking up to {args.max_scenes})", flush=True)
    pairs = [(i, zip_path, sats[k], msks[k], args.out_dir) for i, k in enumerate(keys[: args.max_scenes])]

    saved = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for done_i, ok in enumerate(pool.map(_process_zip_pair, pairs), 1):
            saved += ok
            if done_i % 400 == 0 or done_i == len(pairs):
                print(f"  DeepGlobe processed={done_i}/{len(pairs)} saved={saved}", flush=True)
    if saved >= 100:
        (args.out_dir / ".ready").write_text(f"count={saved}\n")
    print(f"=== DONE: {saved} DeepGlobe 0.30m/px centerline mosaics in {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
