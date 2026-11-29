"""Restore a geometry-only sample from the pinned Adam v2 Training Data release."""
import argparse
import hashlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy.ndimage import distance_transform_edt, label

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
CACHE = ROOT / "artifacts/g6/pool"
BASE = "https://data.mendeley.com/public-api/datasets/576dvrrsdx"
IMAGES = META / "g6_adam_images.json"
CANDIDATES = META / "g6_candidates.json"
REPS = META / "g6_reference_geometries.json"
FAMILIES = ["QSGS", "RSPM", "Voronoi"]
_tls = threading.local()
_lock = threading.Lock()
_accounting = {"downloaded_bytes": 0, "successful_responses": 0, "retries": 0}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rank(key):
    return digest(("porousflow-g6-adam-v1/" + key).encode())


def write_once(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise ValueError(f"Frozen metadata differs: {path}")
        return
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def retrieve(url):
    if not hasattr(_tls, "session"):
        _tls.session = requests.Session()
    for attempt in range(4):
        try:
            resp = _tls.session.get(url, timeout=(12, 35))
            resp.raise_for_status()
            data = resp.content
            with _lock:
                _accounting["successful_responses"] += 1
                _accounting["downloaded_bytes"] += len(data)
            return data
        except requests.RequestException:
            with _lock:
                _accounting["retries"] += 1
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def catalog(folder):
    name, folder_id = folder["name"], folder["id"]
    target = CACHE / "catalog" / (name + ".json")
    if not target.is_file():
        target.write_bytes(retrieve(f"{BASE}/files?folder_id={folder_id}&version=2"))
    entries = json.loads(target.read_bytes())
    jpgs = {r["filename"]: r for r in entries if r["filename"].endswith(".jpg")}
    if set(jpgs) != {f"{i:05d}.jpg" for i in range(300)}:
        raise ValueError(f"Unexpected release JPEG set in {name}")
    return name, jpgs


def select_images():
    if IMAGES.is_file():
        return json.loads(IMAGES.read_bytes())["rows"]
    tree_path = CACHE / "catalog/folders.json"
    if not tree_path.exists():
        tree_path.write_bytes(retrieve(f"{BASE}/folders/2"))
    tree = json.loads(tree_path.read_bytes())
    root_id, = [r["id"] for r in tree if r["name"] == "Training Data"]
    folders = sorted((r for r in tree if r.get("parent_id") == root_id), key=lambda r: r["name"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        dirs = dict(pool.map(catalog, folders))
    names = [f"{fam}{i}" for fam in FAMILIES for i in range(1, 6)]
    if set(dirs) != set(names):
        raise ValueError("Unexpected training release folders")
    numbers = sorted(range(300), key=lambda n: rank(f"allocation/{n}"))
    rows = []
    for i, n in enumerate(numbers):
        folder = names[i % 15]
        r = dirs[folder][f"{n:05d}.jpg"]
        c = r["content_details"]
        rows.append(dict(sample_id=f"adam-{folder.lower()}-{n:05d}", folder=folder,
                         parent_id=None, family=folder[:-1], release_stem=n, filename=r["filename"],
                         file_id=r["id"], sha256=c["sha256_hash"], nbytes=c["size"], url=c["download_url"]))
    selection = json.loads((META / "adam_v2_selection.json").read_bytes())["selection"]
    for item in selection:
        folder = item["folder"]
        rows.append(dict(sample_id=f"adam-real-{folder.lower()}-{Path(item['filename']).stem}",
                         folder=folder, parent_id=item["parent_id"], family=item["parent_id"],
                         release_stem=int(Path(item["filename"]).stem), filename=item["filename"],
                         file_id=item["file_id"], sha256=item["sha256"], nbytes=item["size"], url=item["url"]))
    write_once(IMAGES, dict(doi="10.17632/576dvrrsdx.2", release=2, license="CC BY 4.0",
                            attribution="Andre Adam, Silven Stallard, Huazhen Fang and Xianglin Li",
                            synthetic_release_jpegs=4500, rows=rows))
    return rows


def load_image(row):
    path = CACHE / "original" / row["folder"] / row["filename"]
    existing = ROOT / "artifacts/adam-v2/original" / row["folder"] / row["filename"]
    source = existing if existing.is_file() and row["parent_id"] else path
    data = source.read_bytes() if source.is_file() else retrieve(row["url"])
    if len(data) != row["nbytes"] or digest(data) != row["sha256"]:
        raise ValueError(f"Publisher digest/length mismatch for {row['sample_id']}")
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        part = source.with_suffix(".partial")
        part.write_bytes(data)
        os.replace(part, source)
    with Image.open(io.BytesIO(data)) as img:
        if img.mode == "RGB":
            a = np.asarray(img)
            if np.ptp(a, axis=2).any():
                raise ValueError("Unequal RGB channels")
        raw = np.asarray(img.convert("L"))
    if raw.shape != (128, 128):
        raise ValueError(f"Unexpected shape {raw.shape}")
    native = np.rot90(raw >= 150, -1)
    core = np.ascontiguousarray(native.reshape(32, 4, 32, 4).mean((1, 3)) >= .5)
    mask_path = CACHE / "masks" / (row["sample_id"] + ".npy")
    payload = io.BytesIO()
    np.save(payload, core, allow_pickle=False)
    expected = payload.getvalue()
    if mask_path.exists():
        if mask_path.read_bytes() != expected:
            raise ValueError(f"Frozen mask disagrees with source JPEG: {mask_path}")
    else:
        tmp = mask_path.with_suffix(".partial")
        tmp.write_bytes(expected)
        os.replace(tmp, mask_path)
    return native, core, mask_path


def span(mask):
    ids = label(mask)[0]
    spanning = (set(ids[0]) & set(ids[-1])) - {0}
    return len(spanning), int(np.isin(ids, list(spanning)).sum())


def characterize(row):
    native, core, path = load_image(row)
    # No-slip transverse walls as nearest solid; open faces do not reduce clearance.
    padded = np.pad(~core, ((0, 0), (1, 1)), constant_values=False)
    distance = distance_transform_edt(padded)[:, 1:-1]
    spanning, count = span(~core)
    widest = 0.0
    for threshold in np.unique(distance[distance > 0]):
        if not span(distance >= threshold)[0]:
            break
        widest = float(threshold)
    sample_id = row["sample_id"]
    # D4 canonicalization also identifies rotations/reflections, including reversed flow.
    canonical = min(digest(np.ascontiguousarray(a).tobytes()) for k in range(4)
                    for a in (np.rot90(core, k), np.fliplr(np.rot90(core, k))))
    return dict(id=sample_id, sample_id=sample_id, group_id=row["parent_id"] or sample_id,
                family=row["family"], folder=row["folder"], parent_id=row["parent_id"],
                release_stem=row["release_stem"], file_id=row["file_id"],
                source_sha256=row["sha256"], mask_sha256=digest(path.read_bytes()),
                mask_path=path.relative_to(ROOT).as_posix(), canonical_core_sha256=canonical,
                native_porosity=float((~native).mean()), native_spans=span(~native)[0],
                porosity=float((~core).mean()), spans=spanning, through_pore_fraction=count/core.size,
                widest_path_clearance_px=widest)


def reps(rows):
    seen = [r for r in rows if r["family"] in ("QSGS","RSPM") and r["spans"] and r["native_spans"]]
    # Draw from the first 60 reserved catalog candidates only, never the future blind rows.
    low, high = np.quantile([r["porosity"] for r in seen], [.1,.9])
    result = []
    for role, ordering in [
            ("low_porosity", lambda r: abs(r["porosity"] - low)),
            ("high_porosity", lambda r: abs(r["porosity"] - high)),
            ("narrow_throat", lambda r: r["widest_path_clearance_px"])]:
        v = min((r for r in seen if r["id"] not in [x["id"] for x in result]),
                key=lambda r: (ordering(r), rank(r["sample_id"])))
        result.append(dict(**v, role=role))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    start=time.monotonic()
    for name in ["masks", "catalog"]:
        (CACHE/name).mkdir(parents=True, exist_ok=True)
    images = select_images()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        samples = list(pool.map(characterize, images[:60]))
        write_once(REPS, {"rows": reps(samples)})
        print(f"Validation geometries ready at {REPS}", flush=True)
        samples.extend(pool.map(characterize, images[60:]))
    write_once(CANDIDATES, {"projection":"4x4 solid-block fraction >=0.5 on clockwise rotated intensity>=150 raster",
                            "rows":samples})
    with (CACHE/"runs.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(**_accounting, elapsed_seconds=time.monotonic()-start))+"\n")
    print(json.dumps(_accounting))


if __name__=="__main__":
    main()
