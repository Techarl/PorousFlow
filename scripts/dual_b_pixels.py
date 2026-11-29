"""Recover the released native binary geometry from JPEG bytes and a small correction table.

Generate the table and verify its round trip against the publisher decoder with
python scripts/dual_b_pixels.py --generate. Without --generate, verify the
committed table on all 5,200 samples. Inference uses only NumPy and Pillow.
"""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, features

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
TABLE = META / "dual_b_pixel_corrections.csv"
COLUMNS = [
    "sample_id",
    "geometry_sha256",
    "publisher_file_id",
    "y",
    "x",
    "pil_solid",
    "stb_solid",
    "stb_mask_sha256",
]


def load_corrections(path):
    """Load per-sample corrections, keyed by the stable folder/stem identifier."""
    records = {}
    with Path(path).open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected correction table columns")
        for r in reader:
            key = r["sample_id"]
            identity = (r["geometry_sha256"], r["stb_mask_sha256"])
            entry = records.setdefault(key, (*identity, {}))
            if entry[:2] != identity:
                raise ValueError(f"Conflicting image digests in {key}")
            y, x, old, new = (
                int(r[col]) for col in ("y", "x", "pil_solid", "stb_solid")
            )
            if not (0 <= y < 128 and 0 <= x < 128 and {old, new} == {0, 1}):
                raise ValueError(f"Invalid coordinate or phase in {key}")
            if (y, x) in entry[2]:
                raise ValueError(f"Duplicate coordinate in {key}")
            entry[2][y, x] = old, new
    return records


def _pil_solid(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "JPEG" or image.size != (128, 128):
            raise ValueError("Expected an original 128 x 128 JPEG")
        return np.asarray(image.convert("L")) >= 150


def solid_mask(raw, row, corrections):
    """Return writable bool[y,x], True for solid, in the source orientation.

    row can be a dict, pandas Series or itertuples row with sample_id and
    geometry_sha256. Pass raw publisher JPEG bytes and load_corrections(path).
    """
    if hasattr(row, "sample_id"):
        key, expected = row.sample_id, row.geometry_sha256
    else:
        key, expected = row["sample_id"], row["geometry_sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"JPEG digest mismatch for {key}")
    solid = _pil_solid(raw)
    if key in corrections:
        source, mask_sha, changed = corrections[key]
        if source != expected:
            raise ValueError(f"Correction targets a different image for {key}")
        for (y, x), (old, new) in changed.items():
            if solid[y, x] != old:
                raise ValueError(f"Unexpected PIL phase at {key}, y={y}, x={x}")
            solid[y, x] = new
        if hashlib.sha256(solid.tobytes()).hexdigest() != mask_sha:
            raise ValueError(f"Decoded mask digest mismatch for {key}")
    return solid


def main():
    from dual_b_data_decoder import decoder, gray

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generate", action="store_true")
    args = cli.parse_args()
    stbi = decoder()
    with (META / "dual_b_files.tsv").open(encoding="utf8") as fh:
        ids = {
            (r["folder"], r["filename"]): r["file_id"]
            for r in csv.DictReader(fh, delimiter="\t")
        }
    with (META / "dual_b_rows_stb.tsv").open(encoding="utf8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    target = TABLE.with_suffix(".tmp") if args.generate else TABLE
    changed = []
    verified = Counter()
    if args.generate:
        for r in rows:
            path = Path(r["geometry_path"])
            raw = (ROOT / path).read_bytes()
            exact = gray(stbi, raw)[0] >= 150
            pil = _pil_solid(raw)
            coords = np.argwhere(exact != pil)
            if len(coords) != int(r["pil_to_stb_changed_pixels"]):
                raise ValueError(
                    f"Unexpected decoder discrepancy count in {r['sample_id']}"
                )
            for y, x in coords:
                changed.append(
                    {
                        "sample_id": r["sample_id"],
                        "geometry_sha256": r["geometry_sha256"],
                        "publisher_file_id": ids[(r["folder"], path.name)],
                        "y": y,
                        "x": x,
                        "pil_solid": int(pil[y, x]),
                        "stb_solid": int(exact[y, x]),
                        "stb_mask_sha256": hashlib.sha256(exact.tobytes()).hexdigest(),
                    }
                )
        with target.open("w", encoding="utf8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(changed)
    records = load_corrections(target)
    for r in rows:
        raw = (ROOT / r["geometry_path"]).read_bytes()
        exact = gray(stbi, raw)[0] >= 150
        if not np.array_equal(solid_mask(raw, r, records), exact):
            raise ValueError(f"Full-mask replay differs for {r['sample_id']}")
        verified[r["role"]] += 1
    if (
        sum(verified.values()) != 5200
        or len(records) != 49
        or sum(len(e[2]) for e in records.values()) != 51
    ):
        raise ValueError("Unexpected release coverage")
    if args.generate:
        target.replace(TABLE)
    report = {
        "verified_against_publisher_decoder": verified,
        "corrected_images": len(records),
        "corrected_pixels": sum(len(e[2]) for e in records.values()),
        "pillow": Image.__version__,
        "jpeg_decoder": features.version_codec("jpg"),
        "mask_layout": "bool[y,x], source orientation, >=150 solid",
        "table_sha256_lf": hashlib.sha256(
            TABLE.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    }
    (ROOT / "reports/dual_b_data_pixel_replay.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
