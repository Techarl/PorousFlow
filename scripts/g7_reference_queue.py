"""Meter resumable, bounded, independent single-threaded MAC reference jobs."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from uuid import uuid4

import g7_mac as mac
import numpy as np
from filelock import FileLock
from s5b_run import peak_rss

ROOT = mac.ROOT
OUT = ROOT / "artifacts/g7_reference"
CONTROLS = ROOT / "data/metadata/g7_controls.json"


def free_physical():
    if os.name == "nt":

        class MemoryState(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64),
                ("available", ctypes.c_uint64),
                ("rest", ctypes.c_uint64 * 5),
            ]

        state = MemoryState()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise ctypes.WinError()
        return state.available
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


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
    j = {
        "id": name,
        "mask_path": row.get("mask_path"),
        "mask_sha256": row.get("mask_sha256"),
        "factor": factor,
        "U": 1e-6 * drive,
        "restart": restart,
    }
    return dest, j


def production_rows(path):
    primary = ROOT / "data/metadata/g7_split.json"
    expanded = ROOT / "data/metadata/g7_split_expanded.json"
    stages = [expanded.with_name(f"g7_split_expanded_{n:03d}.json") for n in (24, 100)]
    if path.resolve() not in {q.resolve() for q in [primary, expanded, *stages]}:
        raise ValueError("Frozen base or activated expanded allocation required")
    split = read(path)
    rows = split["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated enrollment")
    if path.resolve() != primary.resolve():
        stage = expanded.with_name(
            f"g7_split_expanded_{split['number_extra']:03d}.json"
        )
        if (
            stage not in stages
            or read(stage) != split
            or (
                path.resolve() != expanded.resolve()
                and path.resolve() != stage.resolve()
            )
        ):
            raise ValueError("Expansion alias and immutable profile differ")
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


def execute(item, cap=None):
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
                timeout=CAP if cap is None else cap,
                check=False,
            )
        result = (
            read(scratch / "solution.json")
            if p.returncode == 0
            else {
                "status": "worker_error",
                "returncode": p.returncode,
                "code": identity(),
            }
        )
    except subprocess.TimeoutExpired:
        result = {"status": "timeout", "code": identity()}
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
            "refine4",
            "refine8",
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
    p.add_argument("--role", choices=("all", "fit", "locked"), default="all")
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
        if args.factor not in (4, 8, 16):
            raise ValueError("Supplementary training mesh uses 4x, 8x or 16x")
        rows = read(ROOT / "data/metadata/g7_train_mesh_panel.json")["rows"]
        if args.factor > 4:
            report = (
                ROOT
                / "reports"
                / (
                    "g7_training_mesh_sensitivity.json"
                    if args.factor == 8
                    else "g7_training_mesh_x8.json"
                )
            )
            targets = {
                r["id"]
                for r in read(report)["rows"]
                if max(
                    abs(r.get("R_relative_change", 0)),
                    r.get("common_core_relative_L2", 0),
                )
                > 0.05
            }
            rows = [r for r in rows if r["id"] in targets]
    elif args.mode == "refine4":
        if args.factor != 4 or args.role == "all":
            raise ValueError("Select one role for the 4x companion reference")
        rows = production_rows(Path(args.path))
        rows = [
            r for r in rows if (r["split"] in ("train", "dev")) == (args.role == "fit")
        ]
        for r in rows:
            ext = OUT / "train_mesh" / r["id"] / "x4-nominal"
            if ext.is_dir():
                result = read(ext / "result.json")
                if (
                    result["code"] != identity()
                    or result["mask_sha256"] != r["mask_sha256"]
                    or result["U"] != 1e-6
                    or mac.sha(ext / "fields.npz") != result["fields_sha256"]
                ):
                    raise ValueError("Reused fine training job changed")
        rows = [
            r
            for r in rows
            if not (OUT / "train_mesh" / r["id"] / "x4-nominal").is_dir()
        ]
    elif args.mode == "refine8":
        if args.factor != 8 or args.ids or not args.path:
            raise ValueError("Adaptive x8 requires an intact, registered scope")
        registry = Path(args.path).resolve()
        if registry not in [
            folder / ("g7_refine8_" + scope + ext + ".json")
            for folder in (ROOT / "data/metadata", OUT / "embargo")
            for scope in ("fit", "locked", "all")
            for ext in ("", "_expanded")
        ]:
            raise ValueError("Unregistered adaptive x8 allocation")
        enrollment = read(registry)
        rows = enrollment["rows"]
        base = (
            ROOT
            / "data/metadata"
            / (
                "g7_split_expanded.json"
                if registry.stem.endswith("_expanded")
                else "g7_split.json"
            )
        )
        if enrollment["production_split_sha256_lf"] != mac.digest_text(base):
            raise ValueError("Allocation changed")
        frozen = {r["id"]: r for r in production_rows(base)}
        if any(r != frozen[r["id"]] for r in rows):
            raise ValueError("Invalid enrollment row")
    elif args.mode == "analytic":
        rows = [{"id": "analytic-parabola"}]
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
        if args.mode in ("labels", "refine4"):
            # Two width-limited CPU lanes. Keep each lane occupied if the other
            # is still factoring a high-porosity case. Reserve cap per live job.
            active = {}
            completed = sum(
                read(path)["process_wall_s"] for path in OUT.rglob("result.json")
            )
            pending = list(jobs)
            latest_extra = 0
            while pending:
                # A development-triggered training tranche takes priority over
                # secondary mesh runs. Previous jobs finish in their original lanes.
                alias = ROOT / "data/metadata/g7_split_expanded.json"
                if args.mode == "refine4" and alias.is_file():
                    expanded = read(alias)
                    if expanded["number_extra"] > latest_extra:
                        latest_extra = expanded["number_extra"]
                        stage = alias.with_name(
                            f"g7_split_expanded_{latest_extra:03d}.json"
                        )
                        extra_jobs = [
                            task(r, 2, "labels")
                            for r in production_rows(stage)
                            if r["split"] == "train"
                            and not (OUT / "labels" / r["id"] / "result.json").is_file()
                        ]
                        if extra_jobs:
                            qualified = read(
                                ROOT / "reports/g7_reference_qualification.json"
                            )
                            if (
                                not qualified["qualified"]
                                or qualified["production_factor"] != 2
                                or qualified["code"] != identity()
                            ):
                                raise ValueError(
                                    "Training expansion needs a qualified reference"
                                )
                            print(
                                f"Prioritizing {len(extra_jobs)} newly activated primary training jobs",
                                flush=True,
                            )
                            pending = extra_jobs + pending
                item = pending.pop(0)
                if (item[0] / "result.json").exists():
                    execute(item)
                    continue
                if len(active) == args.jobs:
                    finished, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in finished:
                        destination = active.pop(future)
                        future.result()
                        completed += read(destination / "result.json")["process_wall_s"]
                if completed + (len(active) + 1) * CAP > 24 * 3600 - 3969.592:
                    raise ValueError(
                        "Reserved production time exceeds cumulative allowance"
                    )
                cap = min(360, CAP) if item[1]["factor"] == 2 else CAP
                active[pool.submit(execute, item, cap)] = item[0]
            for future in active:
                future.result()
            return
        remaining = list(jobs)
        while remaining:
            batch = remaining[: args.jobs]
            if args.factor > 4 and args.mode in ("train_mesh", "refine8"):
                available = free_physical()
                allowed = available - 4 * 1024**3

                def estimate(item):
                    if item[0].exists():
                        return 0
                    previous = (
                        OUT
                        / "train_mesh"
                        / item[1]["id"]
                        / f"x{args.factor // 2}-nominal"
                    )
                    if not previous.is_dir():
                        previous = (
                            OUT
                            / f"refine{args.factor // 2}"
                            / item[1]["id"]
                            / f"x{args.factor // 2}-nominal"
                        )
                    return 8 * read(previous / "result.json")["rss_peak_B"]

                if sum(map(estimate, batch)) > allowed:
                    batch = batch[:1]
                if estimate(batch[0]) > allowed:
                    if args.mode == "refine8":
                        # A reservation rejection has no worker runtime. Keep remaining
                        # independently feasible strata in the queue and permit a later retry.
                        blocked = OUT / "refine8_reservations"
                        blocked.mkdir(exist_ok=True)
                        rec = {
                            "state": "insufficient_reserved_ram",
                            "id": batch[0][1]["id"],
                            "available_B": available,
                            "worker_estimate_B": estimate(batch[0]),
                            "reserve_B": 4 * 1024**3,
                        }
                        save(blocked / (batch[0][1]["id"] + ".json"), rec)
                        print(
                            batch[0][1]["id"], "memory reservation deferred", flush=True
                        )
                        del remaining[0]
                        continue
                    raise MemoryError(
                        f"Per-job reservation {estimate(batch[0])} exceeds accessible limit {allowed}, next id {batch[0][1]['id']}"
                    )
            times = {q: read(q)["process_wall_s"] for q in OUT.rglob("result.json")}
            reserved = sum(not q[0].exists() for q in batch) * CAP
            feasible = sum(
                s
                for q, s in times.items()
                if q.relative_to(OUT).parts[0] not in ("labels", "refine4")
            )
            available_s = min(
                24 * 3600 - 3969.592 - sum(times.values()),
                6 * 3600 - 177.501 - feasible,
            )
            if reserved > available_s:
                batch = batch[:1]
                if sum(not q[0].exists() for q in batch) * CAP > available_s:
                    raise ValueError(
                        f"Remaining allowance {available_s:.1f}s below next worker reservation {CAP}s; queue checkpoint retained"
                    )
            list(pool.map(execute, batch))
            del remaining[: len(batch)]


if __name__ == "__main__":
    main()
