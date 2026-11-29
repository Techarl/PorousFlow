"""Create or restore byte-verified portable geometry, reference and model bundles."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/releases/g6"
KINDS = ("geometry", "reference", "models")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def recorded(kind):
    paths = set()

    def add_tree(folder):
        paths.update(p for p in folder.rglob("*") if p.is_file())

    def read(rel):
        return json.loads((ROOT / rel).read_bytes())

    if kind == "geometry":
        base = ROOT / "artifacts/g6/pool"
        add_tree(base / "catalog")
        paths.update(base.glob("*.cpp"))
        paths.update(base.glob("*.h"))
        for manifest in ("g6_adam_images", "g6_adam_extra_images"):
            for r in read(f"data/metadata/{manifest}.json")["rows"]:
                path = base / "original" / r["folder"] / r["filename"]
                if not path.is_file() and r["parent_id"]:
                    path = (
                        ROOT
                        / "artifacts/adam-v2/original"
                        / r["folder"]
                        / r["filename"]
                    )
                if sha(path) != r["sha256"]:
                    raise ValueError(f"Source changed: {path}")
                paths.add(path)
        for manifest in ("g6_candidates", "g6_extra_candidates"):
            for r in read(f"data/metadata/{manifest}.json")["rows"]:
                p = ROOT / r["mask_path"]
                if sha(p) != r["mask_sha256"]:
                    raise ValueError(f"Mask changed: {p}")
                paths.add(p)
    elif kind == "reference":
        base = ROOT / "artifacts/g6_reference"
        if not (ROOT / "reports/g6_reference_dataset.json").exists():
            raise ValueError("Complete the native-label receipt before packaging")
        for r in read("data/metadata/g6_split.json")["rows"]:
            folder = base / "labels" / r["sample_id"]
            result = json.loads((folder / "result.json").read_bytes())
            if (
                result["status"] == "passed"
                and sha(folder / "fields.npz") != result["fields_sha256"]
            ):
                raise ValueError(f"Changed reference for {r['sample_id']}")
            add_tree(folder)
        for name in ("controls", "probe", "probe_inputs", "work"):
            add_tree(base / name)
    elif kind == "models":
        seal = read("reports/g6_models/selection.json")
        if not seal["all_development_selection_finished"]:
            raise ValueError("Model selection incomplete")
        for member in [*seal["members"], *seal["screening_runs"]]:
            p = ROOT / member["checkpoint"]
            if sha(p) != member["weights_sha256"]:
                raise ValueError(f"Model changed: {p}")
            add_tree(p.parent)
        for rel, digest in read("reports/g6_models/evaluation.json")[
            "export_sha256"
        ].items():
            p = ROOT / rel
            if sha(p) != digest:
                raise ValueError(f"Prediction export changed: {p}")
            paths.add(p)
        for p in (ROOT / "artifacts/g6_models/gpu_jobs").glob("*.json"):
            paths.add(p)
    if not paths:
        raise ValueError(f"Empty bundle: {kind}")
    return sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())


def pack(kind):
    RELEASE.mkdir(parents=True, exist_ok=True)
    archive = RELEASE / (kind + ".zip")
    tmp = archive.with_suffix(".tmp")
    paths = recorded(kind)
    try:
        with zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as out:
            for path in paths:
                info = zipfile.ZipInfo(
                    path.relative_to(ROOT).as_posix(), date_time=(2000, 1, 1, 0, 0, 0)
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as src, out.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst)
        data = {
            "schema": "g6-bundle-v1",
            "archive": archive.name,
            "bytes": tmp.stat().st_size,
            "sha256": sha(tmp),
            "members": len(paths),
            "uncompressed_bytes": sum(p.stat().st_size for p in paths),
        }
        if archive.is_file() and sha(archive) != data["sha256"]:
            raise ValueError(f"Existing release differs: {archive}")
        if data["bytes"] >= 90 * 1024**2:
            raise ValueError(f"Bundle needs splitting before publication: {archive}")
        tmp.replace(archive)
        index = RELEASE / (kind + ".json")
        index.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    finally:
        tmp.unlink(missing_ok=True)
    return data


def restore(kind):
    index = json.loads((RELEASE / (kind + ".json")).read_bytes())
    archive = RELEASE / index["archive"]
    if sha(archive) != index["sha256"] or archive.stat().st_size != index["bytes"]:
        raise ValueError(f"Changed archive: {archive}")
    count = 0
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if len(members) != index["members"] or len(
            {m.filename for m in members}
        ) != len(members):
            raise ValueError("Invalid archive member list")
        for entry in members:
            rel = PurePosixPath(entry.filename)
            if (
                not rel.parts
                or rel.parts[0] != "artifacts"
                or ".." in rel.parts
                or ":" in entry.filename
                or "\\" in entry.filename
            ):
                raise ValueError(f"Invalid archive member: {rel}")
            dest = (ROOT / Path(*rel.parts)).resolve()
            if not dest.is_relative_to((ROOT / "artifacts").resolve()):
                raise ValueError(f"Outside artifact root: {rel}")
            if dest.exists():
                with z.open(entry) as src:
                    if sha(dest) != hashlib.file_digest(src, "sha256").hexdigest():
                        raise ValueError(f"Conflicting local file: {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    with z.open(entry) as src:
                        shutil.copyfileobj(src, out)
                    out.close()
                    # This CLI runs on Windows; a concurrent restore must never clobber a local file.
                    try:
                        os.link(temp, dest)
                    except FileExistsError:
                        if sha(temp) != sha(dest):
                            raise
                finally:
                    out.close()
                    temp.unlink(missing_ok=True)
            count += 1
    return {"verified": index["members"], "restored": count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "restore"])
    parser.add_argument("kind", choices=[*KINDS, "all"], default="all", nargs="?")
    args = parser.parse_args()
    for bundle in KINDS if args.kind == "all" else [args.kind]:
        print(bundle, (pack if args.action == "pack" else restore)(bundle), flush=True)
