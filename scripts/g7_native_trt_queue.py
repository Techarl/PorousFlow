"""Bound and meter native fixed-density kinetic bridge controls in the G7 ledger."""

import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from filelock import FileLock
from g7_final_memory import remaining as cumulative_remaining
from g7_reference_queue import OUT, ROOT, mac, read, save

SPEC = ROOT / "data/metadata/g7_native_trt_protocol.json"
KIN = ROOT / "scripts/g7_native_trt_worker.py"
BASE = OUT / "native_trt"
PY = ROOT / "artifacts/s4_solver/env/Scripts/python.exe"


def remaining():
    feasibility, total = cumulative_remaining()
    marker = OUT / "kinetic_gpu_slot_reserved.json"
    if not marker.exists():
        return feasibility, total
    charged = sum(
        read(p)["process_wall_s"] for p in (OUT / "kinetic_gpu").rglob("result.json")
    )
    outstanding = max(0.0, read(marker).get("total_authorized_probe_s", 420) - charged)
    return feasibility - outstanding, total - outstanding


def job_folder(row, height):
    return BASE / row["id"] / f"H{height}"


def run(task):
    lane, row, height, cap = task
    dest = job_folder(row, height)
    req = {
        "row": row,
        "H": height,
        "protocol_sha256_lf": mac.digest_text(SPEC),
        "worker_sha256_lf": mac.digest_text(KIN),
    }
    if (dest / "result.json").exists():
        if read(dest / "job.json") != req:
            raise ValueError("Cached kinetic job metadata differs")
        r = read(dest / "result.json")
        for name, k in (
            ("fields.npz", "fields_sha256"),
            ("common_fields.npz", "common_fields_sha256"),
            ("history.jsonl", "history_sha256"),
        ):
            if r.get(k) and mac.sha(dest / name) != r[k]:
                raise ValueError("Cached kinetic data differs")
        return r
    if dest.exists():
        raise ValueError(f"Unresolved prior kinetic scratch: {dest}")
    dest.mkdir(parents=True)
    save(dest / "job.json", req)
    jit = OUT / "native_trt_jit" / str(lane)
    jit.mkdir(parents=True, exist_ok=True)
    cfg = jit / "config.json"
    save(cfg, {"cache": {"object_cache": str(jit / "objects")}})
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYSTENCILS_CONFIG=str(cfg),
        PYSTENCILS_CACHE_DIR=str(jit / "sympy-cache"),
    )
    start = time.perf_counter()
    seen = 0
    timed = False
    with (
        (dest / "execution.log").open("w") as log,
        (dest / "timing.jsonl").open("x") as timings,
    ):
        proc = subprocess.Popen(
            [str(PY), str(KIN), str(dest / "job.json")],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        while True:
            now = time.perf_counter() - start
            history = dest / "history.jsonl"
            if history.exists():
                with history.open("rb") as h:
                    h.seek(seen)
                    for data in h:
                        if not data.endswith(b"\n"):
                            break
                        seen += len(data)
                        obs = json.loads(data)
                        timings.write(
                            json.dumps({"step": obs["step"], "elapsed_s": now}) + "\n"
                        )
                    timings.flush()
            if proc.poll() is not None:
                break
            if now >= cap:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                timed = True
                break
            time.sleep(0.4)
    wall = time.perf_counter() - start
    if timed or proc.returncode or not (dest / "worker.json").is_file():
        lines = (
            (dest / "history.jsonl").read_bytes().splitlines()
            if (dest / "history.jsonl").is_file()
            else []
        )
        valid = []
        for line in lines:
            try:
                valid.append(json.loads(line))
            except ValueError:
                break
        r = {
            "id": row["id"],
            "H": height,
            "status": "timeout" if timed else "worker_error",
            "process_returncode": proc.returncode,
            "step": valid[-1]["step"] if valid else 0,
            "last": valid[-1] if valid else None,
            "history_sha256": mac.sha(dest / "history.jsonl") if lines else None,
            "mask_sha256": row["mask_sha256"],
        }
    else:
        r = read(dest / "worker.json")
    r.update(
        worker_cap_s=cap,
        process_wall_s=wall,
        timing_sha256=mac.sha(dest / "timing.jsonl"),
    )
    save(dest / "result.json", r)
    print(r["id"], height, r["status"], r["step"], round(wall, 2), flush=True)
    return r


def wave(rows, height, cap):
    prior = [r for r in rows if not (job_folder(r, height) / "result.json").is_file()]
    remain = min(remaining())
    if prior and sum(cap[r["id"]] for r in prior) + 5 > remain:
        raise ValueError("Unfunded kinetic wave")
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(
            pool.map(run, [(i, r, height, cap[r["id"]]) for i, r in enumerate(rows)])
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("initial", "remaining128", "fine"))
    args = p.parse_args()
    controls = {
        r["id"]: r for r in read(ROOT / "data/metadata/g7_controls.json")["rows"]
    }
    cfg = read(SPEC)
    check = cfg["initial_h128"]
    other = cfg["follow_h128"]
    with FileLock(str(OUT / "queue.lock"), timeout=0):
        if args.phase == "initial":
            wave([controls[i] for i in check], 128, {i: 900 for i in check})
            return
        initial = [read(job_folder(controls[i], 128) / "result.json") for i in check]
        if not any(r.get("kinetic_status") == "passed" for r in initial):
            raise ValueError("Two initial native controls did not kinetically converge")
        if args.phase == "remaining128":
            for off in range(0, len(other), 2):
                wave(
                    [controls[i] for i in other[off : off + 2]],
                    128,
                    {i: 900 for i in other},
                )
            return
        coarse = {
            i: read(job_folder(r, 128) / "result.json") for i, r in controls.items()
        }
        order = check + sorted(other, key=lambda i: (coarse[i]["process_wall_s"], i))
        decisions = []
        pending = list(order)
        while pending:
            ratios = []
            for key, ctrl in controls.items():
                path = job_folder(ctrl, 256) / "result.json"
                if path.exists() and read(path).get("kinetic_status") == "passed":
                    ratios.append(
                        read(path)["process_wall_s"] / coarse[key]["process_wall_s"]
                    )
            multiplier = max(ratios) if ratios else 16.0
            left = min(remaining())
            batch = []
            caps = {}
            reservation = 0
            while pending and len(batch) < (
                2
                if ratios and not (OUT / "kinetic_gpu_slot_reserved.json").exists()
                else 1
            ):
                key = pending[0]
                ctrl = controls[key]
                solved = job_folder(ctrl, 256) / "result.json"
                if coarse[key]["status"] != "passed":
                    decisions.append({"id": key, "decision": "no_eligible_H128"})
                    pending.pop(0)
                    continue
                cap = max(
                    900, math.ceil(1.25 * multiplier * coarse[key]["process_wall_s"])
                )
                extra = 0 if solved.is_file() else cap
                if extra + reservation + 5 > left and batch:
                    break
                pending.pop(0)
                if not solved.is_file() and (cap > 4500 or cap + 5 > left):
                    decisions.append(
                        {
                            "id": key,
                            "decision": "resource_reservation_exceeded",
                            "reserve_s": cap,
                            "available_s": left,
                            "scaling": multiplier,
                        }
                    )
                    continue
                batch.append(ctrl)
                caps[key] = cap
                reservation += extra
            if batch:
                for result in wave(batch, 256, caps):
                    decisions.append(
                        {
                            "id": result["id"],
                            "decision": result["status"],
                            "reserve_s": result["worker_cap_s"],
                            "available_before_wave_s": left,
                            "scaling": multiplier,
                        }
                    )
            save(BASE / "h256_decisions.json", {"rows": decisions})
        print(decisions, flush=True)


if __name__ == "__main__":
    main()
