"""Publish or restore the G7 numerical reference in immutable, size-bounded parts."""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from g7_reference_queue import OUT, ROOT, production_rows, read

RELEASE = ROOT / "data/releases/g7"
LIMIT = 42 * 1024**2
BASE = PurePosixPath("artifacts/g7_reference")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def items(kind):
    if kind == "reference_native_trt_followup":
        receipt = read(ROOT / "reports/g7_native_trt_followup.json")
        base = OUT / "native_trt"
        paths = [base / "next_backend_assignment.json", base / "next_grid_pricing.json"]
        for row in receipt["rows"]:
            if "worker" not in row:
                continue
            folder = ROOT / row["worker"]["folder"]
            for n, k in (
                ("fields.npz", "fields_sha256"),
                ("common_fields.npz", "common_fields_sha256"),
                ("history.jsonl", "history_sha256"),
            ):
                if (
                    row["worker"][k]
                    and digest((folder / n).read_bytes()) != row["worker"][k]
                ):
                    raise ValueError("Changed conditional native field")
            paths.extend(p for p in folder.iterdir() if p.is_file())
        return sorted(paths)
    if kind == "reference_native_trt":
        doc = read(ROOT / "reports/g7_native_trt_bridge.json")
        root = OUT / "native_trt"
        paths = [root / "h256_decisions.json", root / "third_grid_pricing.json"]
        if (root / "third_backend_assignment.json").is_file():
            paths.append(root / "third_backend_assignment.json")
        for row in doc["rows"]:
            for case in row["kinetic_levels"].values():
                src = ROOT / case["folder"]
                raw = read(src / "result.json")
                if case.get("backend") == "gpu" and (src / "worker.json").is_file():
                    raw = read(src / "worker.json")
                for name, key in (
                    ("fields.npz", "fields_sha256"),
                    ("common_fields.npz", "common_fields_sha256"),
                    ("history.jsonl", "history_sha256"),
                    ("timing.jsonl", "timing_sha256"),
                ):
                    if raw.get(key) and digest((src / name).read_bytes()) != raw[key]:
                        raise ValueError("Kinetic archive mismatch " + str(src / name))
                attempts = case.get("all_backend_attempts")
                if attempts:
                    for attempt in attempts:
                        folder = ROOT / attempt["folder"]
                        if (
                            digest((folder / "result.json").read_bytes())
                            != attempt["result_sha256"]
                        ):
                            raise ValueError("Changed preceding GPU attempt receipt")
                        paths.extend(p for p in folder.iterdir() if p.is_file())
                else:
                    paths.extend(p for p in src.iterdir() if p.is_file())
        return sorted(paths)
    if (
        kind in ("reference_refined", "reference_adaptive")
        and not (ROOT / "reports/g7_confirmation_lock.json").is_file()
    ):
        raise ValueError(
            "Finalize the confirmation lock before distributing locked companion outputs"
        )
    if kind == "reference_adaptive":
        receipt = ROOT / "reports/g7_reference_refined_all_expanded_adaptive.json"
        if not receipt.is_file():
            receipt = ROOT / "reports/g7_reference_refined_all_adaptive.json"
        record = read(receipt)
        available = [
            OUT / "refine8" / r["id"] / "x8-nominal"
            for r in record["rows"]
            if r["levels"]
            .get("8", {})
            .get("folder", "")
            .startswith("artifacts/g7_reference/refine8/")
        ]
        final = read(ROOT / "reports/g7_final_x16_reservation.json")
        if not final["complete"]:
            raise ValueError("Wait for all registered x16 decisions")
        for row in final["candidates"]:
            if row.get("measurement"):
                available.append(ROOT / row["measurement"]["folder"])
        if (OUT / "refine16_reservations").is_dir():
            available.append(OUT / "refine16_reservations")
        if (OUT / "refine8_reservations").is_dir():
            available.append(OUT / "refine8_reservations")
        if not available:
            raise ValueError("No adaptive references at receipt")
        return sorted(p for d in available for p in d.rglob("*") if p.is_file())
    if kind in (
        "reference_refined",
        "reference_refined_extension_024",
        "reference_refined_extension_100",
    ):
        rows = production_rows(ROOT / "data/metadata/g7_split.json")
        sources = []
        if kind == "reference_refined":
            sources.append(OUT / "queue_yields")
        else:
            stage = kind.rsplit("_", 1)[1]
            prior = (
                rows
                if stage == "024"
                else production_rows(ROOT / "data/metadata/g7_split_expanded_024.json")
            )
            old = {r["id"] for r in prior}
            rows = [
                r
                for r in production_rows(
                    ROOT / f"data/metadata/g7_split_expanded_{stage}.json"
                )
                if r["id"] not in old
            ]
        for row in rows:
            path = OUT / "refine4" / row["id"] / "x4-nominal"
            previous = OUT / "train_mesh" / row["id"] / "x4-nominal"
            if (path / "result.json").is_file():
                result = read(path / "result.json")
                if (
                    result.get("fields_sha256")
                    and digest((path / "fields.npz").read_bytes())
                    != result["fields_sha256"]
                ):
                    raise ValueError("Fine fields changed")
                sources.append(path)
            elif not (previous / "result.json").exists():
                raise ValueError(
                    "Missing registered second-resolution run " + row["id"]
                )
        return sorted(p for d in sources for p in d.rglob("*") if p.is_file())
    if kind == "reference_mesh":
        if not (ROOT / "reports/g7_training_mesh_sensitivity.json").is_file():
            raise ValueError("Complete the supplementary study first")
        return sorted(
            p
            for p in (OUT / "train_mesh").rglob("*")
            if p.is_file() and p.parent.name in ("x4-nominal", "x8-nominal")
        )
    baseline = production_rows(ROOT / "data/metadata/g7_split.json")
    if kind in ("reference_extension_024", "reference_extension_100"):
        n = kind.rsplit("_", 1)[1]
        prior = (
            baseline
            if n == "024"
            else production_rows(ROOT / "data/metadata/g7_split_expanded_024.json")
        )
        old = {r["id"] for r in prior}
        rows = [
            r
            for r in production_rows(ROOT / f"data/metadata/g7_split_expanded_{n}.json")
            if r["id"] not in old
        ]
        if len(rows) != (24 if n == "024" else 76):
            raise ValueError("Incomplete or repeated expansion tranche")
        sources = []
    else:
        rows = baseline
        sources = [
            OUT / name
            for name in (
                "analytic",
                "bridge",
                "controls",
                "corner",
                "projection",
                "projection_inputs",
                "failed_train_drive",
            )
        ]
    for row in rows:
        folder = OUT / "labels" / row["id"]
        result = read(folder / "result.json")
        if result["status"] == "passed" and not result.get("fields_sha256"):
            raise ValueError("Missing fields: " + row["id"])
        if (
            result.get("fields_sha256")
            and digest((folder / "fields.npz").read_bytes()) != result["fields_sha256"]
        ):
            raise ValueError("Native fields changed: " + row["id"])
        sources.append(folder)
    if any(not d.is_dir() for d in sources):
        raise ValueError("Registered job directory absent")
    return sorted(p for d in sources for p in d.rglob("*") if p.is_file())


def parts(paths):
    out = []
    n = 0
    for path in paths:
        # Store raw NPZ, reserve two header copies per file plus ZIP overhead.
        size = path.stat().st_size + 2 * len(path.as_posix().encode()) + 512
        if size > LIMIT:
            raise ValueError("Single native result exceeds part budget")
        if n + size > LIMIT:
            yield out
            n = 0
            out = []
        out.append(path)
        n += size
    if out:
        yield out


def publish(path, temp):
    if path.exists():
        if digest(path.read_bytes()) != digest(temp.read_bytes()):
            raise ValueError(f"Conflicting published bytes: {path}")
        return
    os.link(temp, path)


def pack(kind):
    RELEASE.mkdir(exist_ok=True, parents=True)
    archives = []
    for i, group in enumerate(parts(items(kind)), 1):
        arc = RELEASE / f"{kind}_{i:02}.zip"
        with tempfile.NamedTemporaryFile(dir=RELEASE, delete=False) as fh:
            temp = Path(fh.name)
        try:
            members = {}
            with zipfile.ZipFile(temp, "w") as z:
                for path in group:
                    rel = path.relative_to(ROOT).as_posix()
                    data = path.read_bytes()
                    e = zipfile.ZipInfo(rel, date_time=(2000, 1, 1, 0, 0, 0))
                    e.compress_type = (
                        zipfile.ZIP_STORED
                        if path.suffix == ".npz"
                        else zipfile.ZIP_DEFLATED
                    )
                    z.writestr(e, data)
                    members[rel] = {"bytes": len(data), "sha256": digest(data)}
            if temp.stat().st_size >= 45 * 1024**2:
                raise ValueError("Part exceeds release budget")
            archives.append(
                {
                    "name": arc.name,
                    "bytes": temp.stat().st_size,
                    "sha256": digest(temp.read_bytes()),
                    "members": members,
                }
            )
            publish(arc, temp)
        finally:
            temp.unlink(missing_ok=True)
    idx = RELEASE / (kind + ".json")
    manifest = {"schema": "g7-native-reference-v1", "stage": kind, "archives": archives}
    # Compare parsed JSON for Git LF/CRLF checkout portability.
    if idx.exists():
        if read(idx) != manifest:
            raise ValueError("Existing bundle index differs")
    else:
        idx.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(
        kind,
        "archives",
        len(archives),
        "bytes",
        sum(a["bytes"] for a in archives),
        "files",
        sum(len(a["members"]) for a in archives),
    )


def restore(kind, root):
    root = root.resolve()
    total = installed = 0
    index = read(RELEASE / (kind + ".json"))
    seen = set()
    for i, a in enumerate(index["archives"], 1):
        if a["name"] != f"{kind}_{i:02}.zip":
            raise ValueError("Unregistered archive name")
        arc = RELEASE / a["name"]
        if arc.stat().st_size != a["bytes"] or digest(arc.read_bytes()) != a["sha256"]:
            raise ValueError("Changed bundle: " + a["name"])
        with zipfile.ZipFile(arc) as z:
            if set(z.namelist()) != set(a["members"]) or len(z.namelist()) != len(
                a["members"]
            ):
                raise ValueError("Unexpected or duplicate entries")
            for key, m in a["members"].items():
                rel = PurePosixPath(key)
                if (
                    rel.is_absolute()
                    or not rel.is_relative_to(BASE)
                    or ".." in rel.parts
                    or ":" in key
                    or "\\" in key
                    or key in seen
                ):
                    raise ValueError("Invalid member path")
                seen.add(key)
                path = (root / Path(*rel.parts)).resolve()
                if not path.is_relative_to((root / BASE).resolve()):
                    raise ValueError("Path escaped native archive")
                data = z.read(key)
                if len(data) != m["bytes"] or digest(data) != m["sha256"]:
                    raise ValueError("Bad native member: " + key)
                total += 1
                if path.exists():
                    if digest(path.read_bytes()) != m["sha256"]:
                        raise ValueError("Conflicting local native file: " + key)
                    continue
                path.parent.mkdir(exist_ok=True, parents=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    stage = Path(f.name)
                    f.write(data)
                try:
                    publish(path, stage)
                    installed += 1
                finally:
                    stage.unlink(missing_ok=True)
    print(kind, "verified", total, "restored", installed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "restore"))
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--extension", action="store_true")
    flags.add_argument("--extension-stage", choices=("024", "100"))
    flags.add_argument("--mesh", action="store_true")
    flags.add_argument("--refined", action="store_true")
    flags.add_argument("--refined-extension", choices=("024", "100"))
    flags.add_argument("--adaptive", action="store_true")
    flags.add_argument("--native-trt", action="store_true")
    flags.add_argument("--native-trt-followup", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.extension or args.extension_stage:
        if args.extension_stage:
            tranches = [args.extension_stage]
        else:
            active = read(ROOT / "data/metadata/g7_split_expanded.json")["number_extra"]
            tranches = ["024"] if active == 24 else ["024", "100"]
        for tranche in tranches:
            kind = "reference_extension_" + tranche
            if args.action == "pack":
                pack(kind)
            else:
                restore(kind, args.root)
        raise SystemExit(0)
    stage = (
        "reference_refined_extension_" + args.refined_extension
        if args.refined_extension
        else "reference_adaptive"
        if args.adaptive
        else "reference_refined"
        if args.refined
        else "reference_mesh"
        if args.mesh
        else "reference"
    )
    if args.native_trt:
        stage = "reference_native_trt"
    if args.native_trt_followup:
        stage = "reference_native_trt_followup"
    if args.action == "pack":
        pack(stage)
    else:
        restore(stage, args.root)
