"""Read the four immutable sandstone files, verify provenance and audit every row."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def invariant_hash(field):
    hashes = []
    for k in range(4):
        rotated = np.rot90(field, k)
        hashes.extend([fingerprint(rotated), fingerprint(np.fliplr(rotated))])
    return min(hashes)


def scan():
    manifest = json.loads((ROOT / "data/metadata/mendeley-v2.json").read_text("utf-8-sig"))
    splits = defaultdict(lambda: defaultdict(set))
    files = {}
    for entry in manifest:
        name = entry["filename"]
        if not name.startswith(("rough_", "smooth_")):
            continue
        path = ROOT / "data/raw" / name
        with path.open("rb") as stream:
            assert path.stat().st_size == entry["size"]
            assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
        split = name.split("_")[1]
        with h5py.File(path, "r") as f:
            layout = {}
            def describe(key, obj):
                layout[key] = dict(shape=obj.shape, dtype=str(obj.dtype)) if isinstance(obj, h5py.Dataset) else "group"
            f.visititems(describe)
            fill, target = f["input/fill"], f["output/p"]
            assert fill.shape == target.shape and fill.shape[1] == 1
            assert len(fill) == len(f["name"])
            ids = Counter()
            counts = Counter()
            ranges = {k: [float("inf"), float("-inf")] for k in ("fill", "p")}
            for i, label in enumerate(f["name"].asstr()):
                match = re.fullmatch(r"2D_porous_(\d+)_(\d+)\.vti(\d*)", label)
                assert match, label
                geometry = int(match[1])
                ids[geometry] += 1
                field = fill[i, 0]
                for key, array in [("fill", field), ("p", target[i, 0])]:
                    counts[key+"_nan"] += int(np.isnan(array).sum())
                    counts[key+"_inf"] += int(np.isinf(array).sum())
                    counts[key+"_constant"] += int(array.max() == array.min())
                    ranges[key][0] = min(ranges[key][0], float(array.min()))
                    ranges[key][1] = max(ranges[key][1], float(array.max()))
                counts["nonbinary_fill_rows"] += int(np.any((field != 1) & (field != 0)))
                # Remove the two 32-cell flow buffers before checking square-core rotations.
                core = field[32:-32, :]
                assert core.shape == (256, 256)
                identities = dict(name=label, geometry_id=geometry, exact=fingerprint(field),
                                  rot_flip=invariant_hash(field), core_rot_flip=invariant_hash(core),
                                  threshold_core_rot_flip=invariant_hash(core >= 0.5))
                for key, value in identities.items():
                    splits[split][key].add(value)
            files[name] = dict(layout=layout, bounds=f["bounds"][:].tolist(),
                               name_example=f["name"].asstr()[0], unique_ids=len(ids),
                               fields_per_id=dict(Counter(ids.values())), counts=dict(counts), ranges=ranges)
    overlap = {k: len(v & splits["validation"][k]) for k, v in splits["train"].items()}
    return dict(files=files, cross_split_overlap=overlap)


if __name__ == "__main__":
    result = scan()
    (ROOT/"reports/audit_counts.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")

