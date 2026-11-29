"""Meter resumable, bounded, independent single-threaded MAC reference jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
from filelock import FileLock

import g7_mac as mac
from s5b_run import peak_rss

ROOT = mac.ROOT
OUT = ROOT / "artifacts/g7_reference"
CONTROLS = ROOT / "data/metadata/g7_controls.json"


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def identity():
    return {p.name: mac.digest_text(p) for p in (mac.SPEC, Path(mac.__file__))}


def worker(path):
    j = read(path / "job.json")
    analytic = j["id"].startswith("analytic-")
    if analytic:
        core = np.zeros((32, 32), bool)
    else:
        p = ROOT / j["mask_path"]
        if mac.sha(p) != j["mask_sha256"]:
            raise ValueError("Input hash")
        core = np.load(p, allow_pickle=False)
    arr, res = mac.run(
        core, j["factor"], j["U"], analytic=analytic, restart=j["restart"]
    )
    np.savez_compressed(path / "fields.npz", **arr)
    save(
        path / "solution.json",
        dict(
            **res,
            id=j["id"],
            rss_peak_B=peak_rss(),
            fields_sha256=mac.sha(path / "fields.npz"),
            code=identity(),
            mask_sha256=j["mask_sha256"],
        ),
    )


def task(row, factor, mode, drive=1.0, restart=False):
    name = row["id"]
    tag = {1.0: "nominal", 0.5: "half", 0.25: "quarter"}[drive]
    dest = (
        OUT / mode / name
        if mode == "labels"
        else OUT / mode / name / f"x{factor}-{tag}"
    )
    j = dict(
        id=name,
        mask_path=row.get("mask_path"),
        mask_sha256=row.get("mask_sha256"),
        factor=factor,
        U=1e-6 * drive,
        restart=restart,
    )
    return dest, j


def production_rows(path):
    primary = ROOT / "data/metadata/g7_split.json"
    expanded = ROOT / "data/metadata/g7_split_expanded.json"
    if path.resolve() not in (primary.resolve(), expanded.resolve()):
        raise ValueError("Frozen base or activated expanded allocation required")
    split = read(path)
    rows = split["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated enrollment")
    if path.resolve() == expanded.resolve():
        base = {r["id"]: r for r in read(primary)["rows"]}
        extras = [r for r in rows if r["id"] not in base]
        if {r["id"] for r in rows if r["id"] in base} != set(base) or not extras:
            raise ValueError("Incomplete extended enrollment")
        if (
            any(r["split"] != "train" for r in extras)
            or split["cumulative_distinct_geometries"] > 512
        ):
            raise ValueError("Invalid expansion")
        for r in rows:
            if r["id"] in base and any(
                r[k] != base[r["id"]][k]
                for k in ("split", "group_id", "mask_path", "mask_sha256")
            ):
                raise ValueError("Base partition changed")
    return sorted(rows, key=lambda r: 0 if r["split"] in ("train", "dev") else 1)


def execute(item):
    dest, j = item
    if (dest / "result.json").exists():
        d = read(dest / "result.json")
        if (
            read(dest / "job.json") != j
            or d.get("code") != identity()
            or (
                d.get("fields_sha256")
                and mac.sha(dest / "fields.npz") != d["fields_sha256"]
            )
        ):
            raise ValueError(f"Changed cached job {dest}")
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    scratch = OUT / "work" / uuid4().hex
    scratch.mkdir(parents=True)
    save(scratch / "job.json", j)
    started = time.perf_counter()
    env = {
        **os.environ,
        **dict.fromkeys(
            (
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        ),
    }
    try:
        with (scratch / "log.txt").open("w") as log:
            p = subprocess.run(
                [sys.executable, __file__, "worker", str(scratch)],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=CAP,
            )
        result = (
            read(scratch / "solution.json")
            if p.returncode == 0
            else dict(status="worker_error", returncode=p.returncode, code=identity())
        )
    except subprocess.TimeoutExpired:
        result = dict(status="timeout", code=identity())
    seconds = time.perf_counter() - started
    save(scratch / "result.json", dict(**result, process_wall_s=seconds))
    scratch.rename(dest)
    print(j["id"], j["factor"], result["status"], round(seconds, 2), flush=True)


def main():
    global CAP
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=[
            "worker",
            "controls",
            "analytic",
            "bridge",
            "labels",
            "projection",
            "failed_train_drive",
            "train_mesh",
        ],
    )
    p.add_argument("path", nargs="?")
    p.add_argument("--factor", type=int, default=1)
    p.add_argument("--cap", type=int, default=180)
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    p.add_argument("--half", action="store_true")
    p.add_argument("--quarter", action="store_true")
    p.add_argument("--restart", action="store_true")
    p.add_argument("--ids", nargs="+")
    args = p.parse_args()
    if args.mode == "worker":
        worker(Path(args.path))
        return
    CAP = args.cap
    if (args.quarter and args.mode != "failed_train_drive") or (
        args.half and args.mode not in ("failed_train_drive", "controls")
    ):
        raise ValueError("Drive change outside registered control protocol")
    if args.mode == "labels":
        receipt = read(ROOT / "reports/g7_reference_qualification.json")
        if (
            not receipt["qualified"]
            or receipt["production_factor"] != args.factor
            or receipt["code"] != identity()
        ):
            raise ValueError("Production reference not qualified")
        rows = production_rows(Path(args.path))
    elif args.mode == "train_mesh":
        if args.factor != 4:
            raise ValueError("Supplementary training mesh uses factor four")
        rows = read(ROOT / "data/metadata/g7_train_mesh_panel.json")["rows"]
    elif args.mode == "analytic":
        rows = [dict(id="analytic-parabola")]
    elif args.mode == "bridge":
        rows = read(ROOT / "data/metadata/g6_reference_geometries.json")["rows"]
    elif args.mode == "projection":
        rows = [
            r
            for r in read(ROOT / "data/metadata/g7_projection_controls.json")["rows"]
            if r["face_spans"] and 256 // r["resolution"] == args.factor
        ]
    elif args.mode == "failed_train_drive":
        if args.factor != 2 or bool(args.half) == bool(args.quarter):
            raise ValueError(
                "Failure diagnostic requires factor two and either half or quarter drive"
            )
        train = [
            r
            for r in production_rows(ROOT / "data/metadata/g7_split.json")
            if r["split"] == "train"
        ]
        outcomes = [(r, read(OUT / "labels" / r["id"] / "result.json")) for r in train]
        failed = [
            (d["equivalent_density_excursion"], r["id"], r)
            for r, d in outcomes
            if d["status"] == "gates_failed"
        ]
        rows = [max(failed, key=lambda a: (a[0], a[1]))[-1]]
    else:
        rows = read(CONTROLS)["rows"]
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
    jobs = [
        task(
            row,
            args.factor,
            args.mode,
            0.25 if args.quarter else 0.5 if args.half else 1,
            args.restart,
        )
        for row in rows
    ]
    OUT.mkdir(exist_ok=True, parents=True)
    with (
        FileLock(str(OUT / "queue.lock"), timeout=0),
        ThreadPoolExecutor(max_workers=args.jobs) as pool,
    ):
        for i in range(0, len(jobs), args.jobs):
            batch = jobs[i : i + args.jobs]
            times = {q:read(q)["process_wall_s"] for q in OUT.rglob("result.json")}
            reserved = sum(not q[0].exists() for q in batch) * CAP
            feasible = sum(s for q,s in times.items() if q.relative_to(OUT).parts[0] != "labels")
            if sum(times.values()) + reserved > 24*3600 - 3969.592 or (
                args.mode != "labels" and feasible + reserved > 6*3600 - 177.501
            ):
                raise ValueError("Reserved time exceeds cumulative allowance")
            list(pool.map(execute, batch))


if __name__ == "__main__":
    main()
