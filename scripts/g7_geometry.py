"""Audit native and majority-projected shapes independently of their flow response."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label

from g6_pool import META, ROOT, span, write_once
from g6_split import group

BASE = ROOT / "artifacts/g7/geometry"
AUDIT = META / "g7_geometry.json"
PANEL = META / "g7_controls.json"


def native_mask(source):
    base = ROOT / ("artifacts/adam-v2/original" if source["parent_id"] else "artifacts/g6/pool/original")
    path = ROOT / source["cache_path"] if "cache_path" in source else base / source["folder"] / source["filename"]
    jpeg = path.read_bytes()
    if hashlib.sha256(jpeg).hexdigest() != source["sha256"] or len(jpeg) != source["nbytes"]:
        raise ValueError("Publisher bytes changed: " + source["sample_id"])
    with Image.open(io.BytesIO(jpeg)) as image:
        if image.mode == "RGB" and np.ptp(np.asarray(image), axis=2).any():
            raise ValueError("Unequal RGB channels")
        raw = np.array(image.convert("L"))
    if raw.shape != (128, 128):
        raise ValueError("Unexpected image shape")
    return np.ascontiguousarray(np.rot90(raw >= 150, -1))


def descriptors(solid):
    pore = ~solid
    count, area = span(pore)
    distance = distance_transform_edt(np.pad(pore, ((0, 0), (1, 1))))[:, 1:-1]
    clearance = 0.0
    values = np.unique(distance[distance > 0])
    lo, hi = 0, len(values)
    while lo < hi:
        mid = (lo + hi) // 2
        if span(distance >= values[mid])[0]:
            clearance = float(values[mid])
            lo = mid + 1
        else:
            hi = mid
    diagonal = label(pore, np.ones((3,3), dtype=bool))[0]
    diagonal_spans = (set(diagonal[0]) & set(diagonal[-1])) - {0}
    return dict(porosity=float(pore.mean()), through_fraction=area/pore.size,
                face_spans=count, eight_link_spans=len(diagonal_spans),
                clearance_px=clearance, clearance_height_fraction=clearance/solid.shape[1])


def row_record(s, history=None, g6_role=None):
    (BASE / "native").mkdir(parents=True, exist_ok=True)
    key = s["sample_id"]
    mask = native_mask(s)
    mpath = BASE / "native" / (key + ".npy")
    memory = io.BytesIO()
    np.save(memory, mask, allow_pickle=False)
    binary = memory.getvalue()
    if mpath.exists() and mpath.read_bytes() != binary:
        raise ValueError(f"Native mask mismatch: {mpath}")
    if not mpath.exists():
        mpath.write_bytes(binary)
    metrics = {}
    for n in (128, 64, 32):
        f = 128 // n
        reduced = mask.reshape(n,f,n,f).mean((1,3)) >= .5
        metrics[str(n)] = descriptors(reduced)
        if history is not None and n == 32 and not np.array_equal(reduced, np.load(ROOT / history[key]["mask_path"])):
            raise ValueError("G6 projection mismatch")
    if history is not None and metrics["128"]["face_spans"] != history[key]["native_spans"]:
        raise ValueError("G6 native connectivity mismatch")
    transforms = [b for k in range(4) for b in (np.rot90(mask,k), np.rot90(mask,k).T)]
    d4 = min(hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in transforms)
    return dict(id=key,sample_id=key,folder=s["folder"],family=s["family"],parent_id=s["parent_id"],
                     group_id=group(s),file_id=s["file_id"],jpeg_sha256=s["sha256"],
                     g6_role=g6_role,
                     mask_path=mpath.relative_to(ROOT).as_posix(),mask_sha256=hashlib.sha256(binary).hexdigest(),
                     canonical_d4_sha256=d4,metrics=metrics)


def build():
    prev = {r["id"]:r for r in json.loads((META / "g6_split.json").read_bytes())["rows"]}
    g6_ctrl = {r["id"] for r in json.loads((META / "g6_reference_geometries.json").read_bytes())["rows"]}
    sources = [r for f in ["g6_adam_images","g6_adam_extra_images"]
               for r in json.loads((META / (f+".json")).read_bytes())["rows"]]
    history = {r["id"]:r for f in ["g6_candidates","g6_extra_candidates"]
               for r in json.loads((META / (f+".json")).read_bytes())["rows"]}
    rows = [row_record(s, history, prev.get(s["sample_id"], {}).get("split") or
                      ("control" if s["sample_id"] in g6_ctrl else None)) for s in sources]
    if len({r["canonical_d4_sha256"] for r in rows}) != len(rows):
        raise ValueError("Dihedral duplicates require joint grouping")
    write_once(AUDIT,dict(schema="g7-geometry-v1",source_doi="10.17632/576dvrrsdx.2",
                          source_license="CC BY 4.0",order="x right, y up; True is solid",rows=rows))
    return rows


def controls(rows):
    old = {r["group_id"] for r in rows if r["g6_role"]}
    roles = [("QSGS",.25,"lower porosity"),("RSPM",.8,"wide throat"),
             ("Voronoi",.5,"native-only face path"),("aluminum_foam_CT",.5,"foam parent"),
             ("carbon_electrode_reconstruction",.5,"carbon parent")]
    controls = []
    for fam, quant, role in roles:
        options = [r for r in rows if r["family"] == fam and r["metrics"]["128"]["face_spans"]]
        if fam=="Voronoi":
            options = [r for r in options if r["metrics"]["32"]["face_spans"]==0]
        # Prefer already engaged ordinals to protect unobserved generation groups.
        old_options = [r for r in options if r["group_id"] in old]
        options = old_options or options
        k = "clearance_px" if fam in ("RSPM","Voronoi") else "porosity"
        ordered = sorted(options,key=lambda r:(r["metrics"]["128"][k],r["id"]))
        r = ordered[round((len(ordered)-1)*quant)]
        controls.append(dict(**r,selection=role))
    output = dict(schema="g7-native-control-panel-v1",selection="Nearest rank by specified geometry variable, then ID. Prefer prior G6-labeled groups; records with no coarse path permitted. No pressure data accessed.",rows=controls)
    write_once(PANEL,output)


if __name__ == "__main__":
    rows = build()
    controls(rows)
    for r in json.loads(PANEL.read_bytes())["rows"]:
        print(r["id"],r["metrics"]["128"],r["metrics"]["32"]["face_spans"])

