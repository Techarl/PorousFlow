"""Pack or restore all newly acquired native JPEGs against their publisher SHA-256."""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from g6_pool import META, ROOT, write_once
from g7_expansion import IMAGES
from g7_extend_geometry import SOURCES

RELEASE = ROOT / "data/releases/g7"
ZIP = RELEASE / "geometry_sources.zip"
INDEX = RELEASE / "geometry_sources.json"
PREFIX = "artifacts/g7/geometry/original/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def items():
    records = {}
    for manifest in (SOURCES, IMAGES):
        for r in json.loads(manifest.read_bytes())["rows"]:
            path = r["cache_path"]
            if (
                path != PREFIX + r["folder"] + "/" + r["filename"]
                or path in records
                or ".." in path
                or ":" in path
            ):
                raise ValueError("Unexpected or repeated native source path")
            records[path] = r
    return records


def verify(data, row):
    if sha(data) != row["sha256"] or len(data) != row["nbytes"]:
        raise ValueError("Native JPEG differs from publisher: " + row["sample_id"])


def pack():
    records = items()
    RELEASE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=RELEASE, delete=False) as f:
        staging = Path(f.name)
    try:
        with zipfile.ZipFile(staging, "w") as out:
            for name, rec in sorted(records.items()):
                data = (ROOT / name).read_bytes()
                verify(data, rec)
                entry = zipfile.ZipInfo(name, (2000, 1, 1, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                out.writestr(entry, data)
        digest = sha(staging.read_bytes())
        if ZIP.exists() and sha(ZIP.read_bytes()) != digest:
            raise ValueError("Existing published bundle differs")
        staging.replace(ZIP)
        write_once(
            INDEX,
            {
                "schema": "g7-native-source-bundle-v1",
                "archive": ZIP.name,
                "members": len(records),
                "bytes": ZIP.stat().st_size,
                "sha256": digest,
                "uncompressed_bytes": sum(r["nbytes"] for r in records.values()),
                "doi": "10.17632/576dvrrsdx.2",
                "license": "CC BY 4.0",
                "attribution": "Andre Adam, Silven Stallard, Huazhen Fang and Xianglin Li",
            },
        )
    finally:
        staging.unlink(missing_ok=True)


def restore(root):
    rec = items()
    expected = json.loads(INDEX.read_bytes())
    if (
        sha(ZIP.read_bytes()) != expected["sha256"]
        or ZIP.stat().st_size != expected["bytes"]
    ):
        raise ValueError("Source bundle SHA-256 or size differs")
    installed = 0
    with zipfile.ZipFile(ZIP) as archive:
        if len(archive.infolist()) != len(rec) or set(archive.namelist()) != set(rec):
            raise ValueError("Source bundle members differ from published manifests")
        for key, row in sorted(rec.items()):
            dest = (root / key).resolve()
            if not dest.is_relative_to((root / PREFIX).resolve()):
                raise ValueError("Invalid source destination")
            data = archive.read(key)
            verify(data, row)
            if dest.exists():
                verify(dest.read_bytes(), row)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
            installed += 1
    print("All", len(rec), "publisher digests verified,", installed, "JPEGs restored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "restore"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == "pack":
        pack()
    else:
        restore(args.root)
