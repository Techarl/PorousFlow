"""Dispatch or account for one disjoint third/next-grid device allocation."""

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import g7_trt_gpu_v2 as confirmed
from filelock import FileLock
from g7_side_job import get, save, sha

ext = confirmed.ext
WORKER = Path(__file__).with_name("g7_trt_upper_gpu_worker.py")


def upper_plan(stage, ident):
    plan_file = ext.CPU / f"{stage}_backend_assignment.json"
    plan = get(plan_file)
    h = plan["selected_H"]
    if (
        plan["schema"] != f"g7-trt-{stage}-backends-v1"
        or (stage == "third" and h not in (384, 512))
        or (stage == "next" and h not in (512, 640))
    ):
        raise ValueError("Unknown stage or selected mesh")
    ids = [r["id"] for r in plan["assignments"]]
    if len(ids) != len(set(ids)):
        raise ValueError("More than one backend was assigned the same geometry")
    entries = [r for r in plan["assignments"] if r["backend"] == "gpu"]
    (match,) = [r for r in entries if r["id"] == ident]
    key = f"{stage}-{ident}-h{h}"
    if (ext.CPU / ident / f"H{h}").exists():
        raise ValueError("CPU ownership already exists for this pair")
    deferral_file = ext.CPU / f"{stage}_gpu_deferrals.json"
    defer = get(deferral_file)["rows"] if deferral_file.exists() else []
    inflation = [1.0]
    for r in entries:
        if r == match:
            break
        past = sorted(
            (ext.GPU / f"{stage}-{r['id']}-h{h}").glob("attempt-*/result.json")
        )
        if not past and not any(d["id"] == r["id"] and d["H"] == h for d in defer):
            raise ValueError("Preceding GPU assignment is still pending")
        if past and (done := get(past[-1]))["status"] == "passed":
            inflation.append(done["process_wall_s"] / r["expected_worker_s"])
    cap = max(
        math.ceil(match["reserve_s"]),
        math.ceil(1.25 * match["expected_worker_s"] * max(inflation)),
    )
    override = match.get("reservation_warning_override", {})
    permitted = cap <= get(ext.SPEC)["third"]["per_job_max_s"] or (
        override.get("max_seconds", 0) >= cap
        and bool(override.get("evidence"))
        and bool(override.get("budget_review"))
    )
    return plan_file, match, key, cap, permitted


def funding(reference_reserve, gpu_reserve):
    if not all(math.isfinite(x) and x >= 0 for x in (reference_reserve, gpu_reserve)):
        raise ValueError("Nonnegative finite operator reserves required")
    now = time.time()
    prior = get(ext.ROOT / "reports/g6_resources.json")["gpu_job_wall_seconds"]
    costs = [get(p) for p in ext.queue.g7_gpu.JOBS.glob("*.json")]
    used = sum(r.get("wall_seconds", max(0.0, now - r["start"])) for r in costs)
    spec = get(ext.ROOT / "data/metadata/g7_goal_budget.json")
    return {
        "numerical_after_reserve_s": min(ext.queue.remaining()) - reference_reserve,
        "gpu_after_reserve_s": 8 * 3600 - 300 - prior - used - gpu_reserve,
        "remaining_elapsed_s": datetime.fromisoformat(
            spec["deadline_including_inter_goal_gap"]
        ).timestamp()
        - now,
    }


def run(stage, ident, ref, gpu, record, retry):
    if not confirmed.price(confirmed.known())["third_eligible"]:
        raise ValueError("Two separately accepted H256 bridges and speeds are required")
    plan, _entry, key, cap, permitted = upper_plan(stage, ident)
    h = get(plan)["selected_H"]
    terminal = sorted((ext.GPU / key).glob("attempt-*/result.json"))
    if terminal and (
        ext.queue.inspect_terminal(terminal[-1].parent)["status"] == "passed"
        or not retry
    ):
        return get(terminal[-1])["status"] == "passed"
    balances = funding(ref, gpu)
    shortage = cap + 10 > min(balances.values())
    dest = ext.CPU / f"{stage}_gpu_deferrals.json"
    if record:
        if terminal or not shortage:
            raise ValueError(
                "Record only an actual funding shortage before any worker started"
            )
        with FileLock(str(dest) + ".lock", timeout=0):
            value = get(dest) if dest.exists() else {"rows": []}
            if not any(r["id"] == ident and r["H"] == h for r in value["rows"]):
                value["rows"].append(
                    {
                        "id": ident,
                        "H": h,
                        "decision": "resource_reservation_exceeded",
                        "reason": "Measured remaining allocation after main reservations",
                        "required_s": cap + 10,
                        "available_s": min(balances.values()),
                        "balances": balances,
                        "reference_reserve_s": ref,
                        "gpu_reserve_s": gpu,
                        "assignment_sha256": sha(plan),
                    }
                )
                save(dest, value)
        return True
    if dest.exists() and any(
        r["id"] == ident and r["H"] == h for r in get(dest)["rows"]
    ):
        raise ValueError(
            "The joint accounting already closed this row as a budget deferral"
        )
    if (
        not permitted
        or shortage
        or not (ext.CPU.parent / "kinetic_gpu_slot_reserved.json").exists()
    ):
        raise ValueError(
            f"Reservation warning, insufficient budget, or missing central slot (hard={cap},balances={balances})"
        )

    def registered(path):
        raw = get(path)
        return {**raw, "stages": {key: {"hard_seconds": cap}}} if path == plan else raw

    with (
        patch.object(ext.queue, "SPEC", plan),
        patch.object(ext.queue, "WORKER", WORKER),
        patch.object(ext.queue, "get", registered),
    ):
        return ext.queue.dispatch(key, retry, ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["third", "next"])
    p.add_argument("--id", required=True)
    p.add_argument("--reserve-reference-s", required=True, type=float)
    p.add_argument("--reserve-gpu-s", type=float, default=0.0)
    p.add_argument("--record-budget-defer", action="store_true")
    p.add_argument("--retry-after-fix", action="store_true")
    a = p.parse_args()
    sys.exit(
        0
        if run(
            a.stage,
            a.id,
            a.reserve_reference_s,
            a.reserve_gpu_s,
            a.record_budget_defer,
            a.retry_after_fix,
        )
        else 1
    )
