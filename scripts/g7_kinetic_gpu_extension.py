"""Price registered kinetic controls; dispatch one explicitly funded device test."""

import argparse
import json
import math
import sys
from contextlib import ExitStack
from unittest.mock import patch

import g7_kinetic_gpu_queue as queue
from g7_side_job import get, save, sha

ROOT = queue.ROOT
SPEC = ROOT / "data/metadata/g7_kinetic_gpu_extension.json"
WORKER = ROOT / "scripts/g7_kinetic_gpu_extension_worker.py"
CPU = ROOT / "artifacts/g7_reference/native_trt"
GPU = queue.OUT
REPORT = ROOT / "reports/g7_trt_gpu_capacity.json"
ASSIGN = CPU / "third_backend_assignment.json"


def trace(folder):
    result = get(folder / "result.json")
    times = [json.loads(i) for i in (folder / "timing.jsonl").read_bytes().splitlines()]
    if (
        result["status"] != "passed"
        or len(times) < 2
        or result.get("wall_seconds_is_upper_bound")
    ):
        raise ValueError("A passed reference with measured throughput is required")
    a, b = times[0], times[-1]
    if b["step"] <= a["step"] or b["elapsed_s"] <= a["elapsed_s"]:
        raise ValueError("Invalid timing trace")
    dt = (b["elapsed_s"] - a["elapsed_s"]) / (b["step"] - a["step"])
    return {
        "last_step": b["step"],
        "wall_s": result["process_wall_s"],
        "seconds_per_step": dt,
        "overhead_s": max(0, result["process_wall_s"] - dt * b["step"]),
        "timing_sha256": sha(folder / "timing.jsonl"),
        "result_sha256": sha(folder / "result.json"),
    }


def offer(steps, h, gpu256, overhead, inflation):
    ratio = h / 256
    n = max(int(6500 * (h // 32) ** 2), math.ceil(steps * ratio**2))
    nominal = overhead + n * gpu256["seconds_per_step"] * ratio**2
    return {
        "H": h,
        "estimated_steps": n,
        "estimated_worker_s": nominal,
        "reserve_s": math.ceil(1.25 * nominal * inflation),
    }


def verified_device(stage):
    candidates = sorted((GPU / stage).glob("attempt-*/result.json"))
    if not candidates:
        return None
    out = candidates[-1].parent
    r = queue.inspect_terminal(out)
    if r["status"] != "passed":
        return None
    if not get(out / "comparison.json")["passed"]:
        raise ValueError("GPU receipt and comparison disagree")
    return out


def price():
    p = get(SPEC)
    spec = p["h256"]
    rid = spec["id"]
    cpu128 = CPU / "adam-rspm1-00077/H128"
    cpu256 = CPU / rid / "H256"
    records = {
        "schema": "g7-trt-gpu-capacity-v1",
        "policy_sha256": sha(SPEC),
        "CPU_H256": trace(cpu256),
        "H256_eligible": False,
        "third_eligible": False,
        "offers": [],
    }
    base = verified_device("native")
    if base is None:
        records["reason"] = "awaiting passed original H128 parity"
        return records
    g = trace(base)
    c = trace(cpu128)
    speed = c["seconds_per_step"] / g["seconds_per_step"]
    n = records["CPU_H256"]["last_step"]
    estimates = [
        g["overhead_s"] + ratio * g["seconds_per_step"] * n for ratio in [1, 2, 4]
    ]
    reserve = math.ceil(spec["margin"] * estimates[1])
    records.update(
        GPU_H128=g,
        CPU_H128=c,
        H128_warm_speedup=speed,
        H256_scenarios_s=estimates,
        H256_midpoint_reserve_s=reserve,
        H256_eligible=(
            speed >= spec["minimum_H128_warm_speedup"] and reserve <= spec["hard_s"]
        ),
    )
    panel = verified_device("h256")
    if panel is None or not records["H256_eligible"]:
        records["reason"] = "H256 registered repeat is pending, failed or infeasible"
        return records
    g2 = trace(panel)
    speed = records["CPU_H256"]["wall_s"] / g2["wall_s"]
    eligible = speed >= p["third"]["minimum_matched_H256_inclusive_speedup"]
    records.update(GPU_H256=g2, H256_inclusive_speedup=speed, third_eligible=eligible)
    if not eligible:
        return records
    overhead = max(g["overhead_s"], g2["overhead_s"])
    for row in get(ROOT / "data/metadata/g7_controls.json")["rows"]:
        ident = row["id"]
        terminal = CPU / ident / "H256" / "result.json"
        if terminal.exists() and (r := get(terminal))["status"] == "passed":
            for h in (384, 512):
                baseline = offer(r["step"], h, g2, overhead, 1.0)
                records["offers"].append(
                    {
                        "id": ident,
                        **baseline,
                        "within_per_job_max": baseline["reserve_s"]
                        <= p["third"]["per_job_max_s"],
                    }
                )
    return records


def third(stage, sample_id, capacity):
    if not capacity["third_eligible"] or not ASSIGN.exists():
        raise ValueError("Passed H256 and joint grid/backend allocation required")
    allocation = get(ASSIGN)
    h = allocation["selected_H"]
    if allocation["schema"] != "g7-trt-third-backends-v1" or h not in (384, 512):
        raise ValueError("Unknown third-grid allocation")
    entries = allocation["assignments"]
    if len({r["id"] for r in entries}) != len(entries):
        raise ValueError("Multiple backends for one geometry")
    targets = [r for r in entries if r["backend"] == "gpu"]
    (match,) = [r for r in targets if r["id"] == sample_id]
    key = f"third-{sample_id}-h{h}"
    if (CPU / sample_id / f"H{h}").exists():
        raise ValueError("The original CPU worker already owns this geometry and level")
    if not (CPU.parent / "kinetic_gpu_slot_reserved.json").exists():
        raise ValueError(
            "Numerical operator must reserve one of the two reference slots"
        )
    observed = [1.0]
    for r in targets:
        if r == match:
            break
        prior = sorted((GPU / f"third-{r['id']}-h{h}").glob("attempt-*/result.json"))
        if not prior:
            raise ValueError("Honor the sealed GPU geometry order")
        result = get(prior[-1])
        expected = next(
            o["estimated_worker_s"]
            for o in capacity["offers"]
            if o["id"] == r["id"] and o["H"] == h
        )
        if result["status"] == "passed":
            observed.append(result["process_wall_s"] / expected)
    (eligible,) = [
        o for o in capacity["offers"] if o["id"] == sample_id and o["H"] == h
    ]
    cap = max(
        math.ceil(1.25 * eligible["estimated_worker_s"] * max(observed)),
        math.ceil(match["reserve_s"]),
    )
    if cap > get(SPEC)["third"]["per_job_max_s"]:
        override = match.get("reservation_warning_override", {})
        if not (
            override.get("max_seconds", 0) >= cap
            and override.get("evidence")
            and override.get("budget_review")
        ):
            raise ValueError(
                "Reservation exceeds the initial warning; record a bounded measured override in the joint ledger"
            )
    return key, cap


def run(stage, sample, reserve, retry):
    capacity = price()
    save(REPORT, capacity)
    if stage == "price":
        print(REPORT, capacity["H256_eligible"], capacity["third_eligible"])
        return True
    if reserve is None or reserve < 0:
        raise ValueError("Provide the main numerical reserve in seconds")
    if not capacity["H256_eligible"]:
        raise ValueError(
            "H256 acceleration or projected cost failed the preregistration"
        )
    if not (CPU.parent / "kinetic_gpu_slot_reserved.json").exists():
        raise ValueError("Central operator must first reserve a reference slot")
    key, cap = (
        ("h256", get(SPEC)["h256"]["hard_s"])
        if stage == "h256"
        else third(stage, sample, capacity)
    )

    # Reuse the frozen registered process-tree launcher, GPU lock, receipt hashing
    # and recovery. An isolated call supplies this stage's entry point and hard cap.
    def registered_read(path):
        raw = get(path)
        if path == SPEC:
            return {**raw, "stages": {key: {"hard_seconds": cap}}}
        return raw

    with ExitStack() as stack:
        for name, value in {
            "SPEC": SPEC,
            "WORKER": WORKER,
            "get": registered_read,
        }.items():
            stack.enter_context(patch.object(queue, name, value))
        return queue.dispatch(key, retry, reserve)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["price", "h256", "third"])
    p.add_argument("--id")
    p.add_argument("--reserve-reference-s", type=float)
    p.add_argument("--retry-after-fix", action="store_true")
    a = p.parse_args()
    sys.exit(0 if run(a.stage, a.id, a.reserve_reference_s, a.retry_after_fix) else 1)
