"""Execute assigned host rows and merge terminal, disjoint device rows."""

import math
import time

from filelock import FileLock
from g7_native_trt_queue import BASE, remaining, wave
from g7_reference_queue import OUT, ROOT, mac, read, save


def gpu_folder(ident, height, stage="third"):
    root = OUT / "kinetic_gpu" / f"{stage}-{ident}-h{height}"
    attempts = sorted(root.glob("attempt-*/result.json"))
    return attempts[-1].parent if attempts else None


def kinetic_result(folder):
    record = read(folder / "result.json")
    if folder.is_relative_to(OUT / "kinetic_gpu"):
        info = (
            read(folder / "worker.json") if (folder / "worker.json").is_file() else {}
        )
        valid = record["status"] == "passed" and record.get("numerically_passed")
        return {
            **info,
            "status": info.get("status", "worker_error") if valid else record["status"],
            "id": info.get("id"),
            "H": info.get("H"),
            "step": info.get("step", 0),
            "worker_cap_s": record.get("hard_seconds"),
            "process_wall_s": record["process_wall_s"],
            "backend": "gpu",
        }
    return {**record, "backend": "cpu"}


def gpu_deferral(ident, height, stage="third"):
    path = BASE / f"{stage}_gpu_deferrals.json"
    if not path.is_file():
        return None
    return next(
        (r for r in read(path)["rows"] if r["id"] == ident and r["H"] == height), None
    )


def run_joint(allocation):
    plan = read(allocation)
    h = plan["selected_H"]
    rows = {r["id"]: r for r in read(ROOT / "data/metadata/g7_controls.json")["rows"]}
    stage = "next" if plan["schema"] == "g7-trt-next-backends-v1" else "third"
    loc = BASE / f"{stage}_grid_pricing.json"
    cpu_forecasts = plan.get("cpu_forecasts") or {
        str(h): {
            i: o["cpu"] for i, o in plan.get("all_offers", {}).items() if "cpu" in o
        }
    }
    obj = {
        "complete": False,
        "selected_H": h,
        "assignment_sha256_lf": mac.digest_text(allocation),
        "initial_feasibility_s": plan["available_shared_s"],
        "forecasts": {
            key: list(items.values()) for key, items in cpu_forecasts.items()
        },
        "H256_ineligible": [
            x["id"]
            for x in plan["assignments"]
            if x.get("reason") == "H256_unavailable_or_ineligible"
        ],
        "order": plan["order"],
        "decisions": [],
    }
    if loc.exists():
        previous = read(loc)
        if previous.get("assignment_sha256_lf") != obj["assignment_sha256_lf"]:
            raise ValueError("CPU-only and joint allocations conflict")
        if previous.get("complete"):
            return
        obj = previous
    terminal = {x["id"] for x in obj["decisions"]}
    pending = [
        x
        for x in plan["assignments"]
        if x["backend"] == "cpu" and x["id"] not in terminal
    ]
    gpu = [x for x in plan["assignments"] if x["backend"] == "gpu"]
    with FileLock(str(OUT / "queue.lock"), timeout=0):
        while pending:
            k = 1 if gpu or (OUT / "kinetic_gpu_slot_reserved.json").exists() else 2
            batch = pending[:k]
            del pending[:k]
            costs = cpu_forecasts[str(h)]
            factor = max(
                [1.0]
                + [
                    r["actual_s"] / costs[r["id"]]["estimated_worker_s"]
                    for r in obj["decisions"]
                    if r.get("backend") == "cpu" and r.get("kinetic_status") == "passed"
                ]
            )
            caps = {r["id"]: math.ceil(r["reserve_s"] * factor) for r in batch}
            available = min(remaining())
            others = sum(r["reserve_s"] for r in pending) + sum(
                r["reserve_s"]
                for r in gpu
                if not gpu_folder(r["id"], h, stage)
                and not gpu_deferral(r["id"], h, stage)
            )
            admitted = []
            for a in batch:
                available_for_row = (
                    available
                    - others
                    - sum(caps[x["id"]] for x in admitted)
                    - sum(b["reserve_s"] for b in batch[batch.index(a) + 1 :])
                )
                if caps[a["id"]] + 5 > available_for_row:
                    obj["decisions"].append(
                        {
                            "id": a["id"],
                            "backend": "cpu",
                            "decision": "resource_reservation_exceeded",
                            "reserve_s": caps[a["id"]],
                            "available_before_wave_s": available_for_row,
                            "remaining_allocations_reserved_s": others,
                        }
                    )
                else:
                    admitted.append(a)
            for v in wave([rows[r["id"]] for r in admitted], h, caps):
                obj["decisions"].append(
                    {
                        "id": v["id"],
                        "backend": "cpu",
                        "decision": v["status"],
                        "kinetic_status": v.get("kinetic_status"),
                        "reserve_s": v["worker_cap_s"],
                        "actual_s": v["process_wall_s"],
                        "available_before_wave_s": available,
                    }
                )
            save(loc, obj)
    for assignment in plan["assignments"]:
        ident = assignment["id"]
        if any(r["id"] == ident for r in obj["decisions"]):
            continue
        if assignment["backend"] == "gpu":
            dest = gpu_folder(ident, h, stage)
            while dest is None and not gpu_deferral(ident, h, stage):
                time.sleep(5)
                dest = gpu_folder(ident, h, stage)
            if dest is None:
                excluded = gpu_deferral(ident, h, stage)
                if (
                    excluded["decision"] != "resource_reservation_exceeded"
                    or not excluded["reason"]
                ):
                    raise ValueError("GPU deferral needs an explicit cost reason")
                obj["decisions"].append(
                    {**excluded, "backend": "gpu", "reserve_s": excluded["required_s"]}
                )
                save(loc, obj)
                continue
            v = kinetic_result(dest)
            obj["decisions"].append(
                {
                    "id": ident,
                    "backend": "gpu",
                    "decision": v["status"],
                    "kinetic_status": v.get("kinetic_status"),
                    "reserve_s": assignment["reserve_s"],
                    "actual_s": v["process_wall_s"],
                    "folder": dest.relative_to(ROOT).as_posix(),
                    "available_before_wave_s": plan["available_shared_s"],
                }
            )
        elif assignment["backend"] == "deferred":
            obj["decisions"].append(
                {
                    "id": ident,
                    "backend": "deferred",
                    "decision": assignment.get(
                        "reason", "resource_reservation_exceeded"
                    ),
                    "reserve_s": assignment.get("reserve_s", 0),
                    "available_s": plan["available_shared_s"],
                }
            )
        save(loc, obj)
    obj["complete"] = True
    save(loc, obj)
    print(
        "Completed joint native kinetic allocation",
        h,
        [(v["id"], v["decision"]) for v in obj["decisions"]],
        flush=True,
    )
