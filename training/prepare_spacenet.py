"""Download & prepare SpaceNet-3 (Khartoum, Vegas, Paris, Shanghai) + SpaceNet-5 (Mumbai, Moscow) 1300x1300 mosaics.

All scenes are 0.30 m/px WorldView-3 imagery with exact hand-annotated road centerlines (zero OAM-OSM drift!)
and 100% outside all 3 HOTOSM competition countries (Sierra Leone, Kenya, South Africa).
Especially valuable for African/LMIC informal road topology:
  - SpaceNet-3 AOI_5_Khartoum (Sudan: unpaved African urban/peri-urban roads & alleys)
  - SpaceNet-5 AOI_8_Mumbai   (India: ultra-dense informal settlements, narrow lanes & footpaths)
"""
import argparse
import csv
import json
import tarfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import requests
from scipy.ndimage import distance_transform_edt
import shapely
from shapely.geometry import shape
import tifffile

from mosaics import DIST_SCALE, FILL_RGB, _rasterize_line_1px
from prepare_spacenet_mosaics import ALL_CITIES as SN3_CITIES, list_city_scenes as list_sn3_scenes, process_one as process_sn3_one

BASE = "https://spacenet-dataset.s3.amazonaws.com"


def _download(path, **params):
    for attempt in range(5):
        try:
            r = requests.get(f"{BASE}/{path}", params=params, timeout=(20, 120))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))


def _list_s3_keys(prefix):
    params = {"list-type": "2", "prefix": prefix}
    keys = []
    while True:
        page = ET.fromstring(_download("", **params))
        keys.extend(n.text for n in page.findall(".//{*}Key"))
        tok = page.findtext("{*}NextContinuationToken")
        if tok is None:
            break
        params["continuation-token"] = tok
    return keys


def _rasterize_tif_and_geo_lines(tif_bytes, geojson_bytes, out_path: Path, city: str):
    import rasterio
    from rasterio.io import MemoryFile

    if out_path.exists():
        return "cached"
    with MemoryFile(tif_bytes) as mf:
        with mf.open() as ds:
            # Read first 3 RGB bands (PS-RGB is 3-band uint16/uint8)
            arr = ds.read([1, 2, 3])  # (3, H, W)
            inv_tf = ~ds.transform
            H, W = ds.height, ds.width
    pix = np.transpose(arr, (1, 2, 0))
    valid = np.any(pix > 0, axis=-1)
    if valid.mean() < 0.25:
        return "skip_nodata"

    samp = pix[::4, ::4][valid[::4, ::4]]
    lo, hi = np.percentile(samp, [2, 98], axis=0)
    rgb = np.round(((pix - lo) / np.maximum(hi - lo, 1.0)).clip(0, 1) * 255).astype(np.uint8)
    rgb[~valid] = FILL_RGB

    gj = json.loads(geojson_bytes.decode("utf-8"))
    feats = gj.get("features", [])
    cl = np.zeros((H, W), dtype=bool)
    has_road = False
    for ft in feats:
        geom = ft.get("geometry")
        if not geom:
            continue
        g = shape(geom)
        for p in shapely.get_parts(g):
            if p.geom_type != "LineString" or p.length <= 0:
                continue
            coords = list(p.coords)
            for i in range(len(coords) - 1):
                c0, r0 = inv_tf * (coords[i][0], coords[i][1])
                c1, r1 = inv_tf * (coords[i + 1][0], coords[i + 1][1])
                _rasterize_line_1px(cl, c0, r0, c1, r1)
                has_road = True

    mpp = 0.30
    if has_road and cl.any():
        dm = distance_transform_edt(~cl).astype(np.float32) * mpp
        dist_q = np.clip(np.rint(dm * DIST_SCALE), 0, 255).astype(np.uint8)
    else:
        dist_q = np.full((H, W), 255, dtype=np.uint8)
        has_road = False

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rgb=rgb, valid=valid, dist_q=dist_q, city=city, has_road=has_road)
    tmp.replace(out_path)
    return "ok"


def prepare_sn5_city(city: str, out_dir: Path, max_scenes: int = 800, workers: int = 12, seed: int = 42):
    """Stream SpaceNet-5 PS-RGB + geojson_roads_speed directly from S3 (unpacked or tarball fallback)."""
    # Try unpacked prefix first
    for base_pref in (f"spacenet/SN5_roads/train/{city}/", f"spacenet/SN5_roads/{city}/"):
        keys = _list_s3_keys(base_pref)
        tifs = [k for k in keys if "/PS-RGB/" in k and k.endswith(".tif")]
        gjs = {Path(k).stem.replace("geojson_roads_speed", "PS-RGB"): k for k in keys if k.endswith(".geojson")}
        if tifs and gjs:
            print(f"[SN5] Found {len(tifs)} unpacked PS-RGB tifs + {len(gjs)} geojsons under {base_pref}", flush=True)
            pairs = []
            for tk in sorted(tifs):
                stem = Path(tk).stem
                # Match chip suffix (e.g. chip123)
                chip = stem.split("_PS-RGB_")[-1] if "_PS-RGB_" in stem else stem
                gk = gjs.get(stem)
                if gk is None:
                    for gstem, gpath in gjs.items():
                        if gstem.endswith(chip):
                            gk = gpath
                            break
                if gk is not None:
                    pairs.append((f"SN5_{city}_{chip}", tk, gk))
            rng = np.random.default_rng(seed)
            if len(pairs) > max_scenes:
                idx = rng.choice(len(pairs), size=max_scenes, replace=False)
                pairs = [pairs[i] for i in sorted(idx)]
            ok = cached = skip = 0
            def _run_one(item):
                sid, tk, gk = item
                dst = out_dir / f"{sid}.npz"
                if dst.exists():
                    return "cached"
                return _rasterize_tif_and_geo_lines(_download(tk), _download(gk), dst, f"SN5_{city}")
            with ThreadPoolExecutor(workers) as pool:
                for st in pool.map(_run_one, pairs):
                    if st == "ok": ok += 1
                    elif st == "cached": cached += 1
                    else: skip += 1
            print(f"[SN5] {city}: ok={ok}, cached={cached}, skip={skip}", flush=True)
            return ok + cached
    print(f"[SN5] No unpacked PS-RGB found for {city}; checking tarballs...", flush=True)
    tar_keys = _list_s3_keys("spacenet/SN5_roads/tarballs/")
    matches = [k for k in tar_keys if city in k and "train" in k and k.endswith(".tar.gz")]
    if not matches:
        print(f"[SN5] No tarball found for {city} (available: {tar_keys[:8]})", flush=True)
        return 0
    tk = matches[0]
    tmp_tar = out_dir / f".tmp_{city}.tar.gz"
    print(f"[SN5] Streaming tarball {tk} ...", flush=True)
    with requests.get(f"{BASE}/{tk}", stream=True, timeout=(20, 300)) as r:
        r.raise_for_status()
        with tmp_tar.open("wb") as fp:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    fp.write(chunk)
    tifs_m, gjs_m = {}, {}
    ok = cached = skip = 0
    with tarfile.open(tmp_tar, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if not m.isfile():
                continue
            if "/PS-RGB/" in m.name and m.name.endswith(".tif"):
                chip = Path(m.name).stem.split("_PS-RGB_")[-1]
                tifs_m[chip] = m
            elif "geojson_roads_speed" in m.name and m.name.endswith(".geojson"):
                chip = Path(m.name).stem.split("geojson_roads_speed_")[-1]
                gjs_m[chip] = m
        chips = sorted(set(tifs_m) & set(gjs_m))
        rng = np.random.default_rng(seed)
        if len(chips) > max_scenes:
            chips = [chips[i] for i in sorted(rng.choice(len(chips), size=max_scenes, replace=False))]
        print(f"[SN5] Extracting {len(chips)} matched scenes from {city} tarball...", flush=True)
        for ch in chips:
            dst = out_dir / f"SN5_{city}_{ch}.npz"
            if dst.exists():
                cached += 1
                continue
            tb = tf.extractfile(tifs_m[ch]).read()
            gb = tf.extractfile(gjs_m[ch]).read()
            st = _rasterize_tif_and_geo_lines(tb, gb, dst, f"SN5_{city}")
            if st == "ok": ok += 1
            else: skip += 1
    tmp_tar.unlink(missing_ok=True)
    print(f"[SN5] {city} tarball done: ok={ok}, cached={cached}, skip={skip}", flush=True)
    return ok + cached


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sn3-max-per-city", type=int, default=600)
    p.add_argument("--sn5-cities", nargs="*", default=["AOI_8_Mumbai", "AOI_7_Moscow"])
    p.add_argument("--sn5-max-per-city", type=int, default=700)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. SpaceNet-3 (Khartoum, Vegas, Paris, Shanghai)
    jobs = []
    for city in SN3_CITIES:
        items = list_sn3_scenes(city)
        if len(items) > args.sn3_max_per_city:
            idx = rng.choice(len(items), size=args.sn3_max_per_city, replace=False)
            items = [items[i] for i in sorted(idx)]
        print(f"[SN3] Selected {len(items)} scenes from {city}", flush=True)
        jobs.extend(items)
    t0 = time.monotonic()
    ok = cached = skipped = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (_, status) in enumerate(pool.map(lambda j: process_sn3_one(j, args.out_dir), jobs), 1):
            if status == "ok": ok += 1
            elif status == "cached": cached += 1
            else: skipped += 1
            if i % 100 == 0 or i == len(jobs):
                print(f"[SN3] progress: {i}/{len(jobs)} (ok={ok}, cached={cached}, skip={skipped}) in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. SpaceNet-5 (Mumbai, Moscow)
    for city in args.sn5_cities:
        try:
            prepare_sn5_city(city, args.out_dir, max_scenes=args.sn5_max_per_city, workers=args.workers, seed=args.seed)
        except Exception as e:
            print(f"[SN5] WARNING: failed {city}: {e}", flush=True)

    saved = sorted(f.name for f in args.out_dir.glob("*.npz"))
    print(f"DONE SpaceNet-3+5 corpus: {len(saved)} total 1300x1300 0.30m/px scenes ready in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
