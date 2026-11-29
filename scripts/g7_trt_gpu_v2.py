"""Reproduce the QSGS v2 diagnostic and schedule the independent registered RSPM check."""

import argparse
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import g7_kinetic_gpu_extension as ext
import g7_trt_v2_comparison as v2
from g7_side_job import get, save, sha

RETRO = ext.ROOT / "reports/g7_trt_gpu_qsgs_v1_v2.json"
REPORT = ext.ROOT / "reports/g7_trt_gpu_capacity_v2.json"
TARGET = "h256-rspm-v2"
WORKER = Path(__file__).with_name("g7_trt_gpu_v2_worker.py")


def known():
    p = ext.GPU / "h256/attempt-001"
    receipt = ext.queue.inspect_terminal(p)
    if receipt["status"] != "failed" or receipt["wall_seconds_is_upper_bound"]:
        raise ValueError(
            "Registered retrospective attempt is not the measured v1 failure"
        )
    r = v2.audit(ext.CPU / v2.CONFIG["known_id"] / "H256", p, p / "comparison.json")
    r.update(
        cohort="retrospective",
        attempt_status=receipt["status"],
        gpu_process_wall_s=receipt["process_wall_s"],
        gpu_meter_sha256=sha(ext.ROOT / receipt["meter_path"]),
        v1_gpu_receipt_sha256=sha(p / "result.json"),
        inclusive_speedup=r["cpu_process_wall_s"] / receipt["process_wall_s"],
    )
    return r


def observed_trace(folder, accepted):
    # Scientific adjudication is supplied separately. Keep the failed original receipt intact.
    if not accepted:
        raise ValueError("No accepted device-adjudication evidence")
    q = get(folder / "result.json")
    a = [
        json.loads(line) for line in (folder / "timing.jsonl").read_bytes().splitlines()
    ]
    dt = (a[-1]["elapsed_s"] - a[0]["elapsed_s"]) / (a[-1]["step"] - a[0]["step"])
    return {
        "seconds_per_step": dt,
        "last_step": a[-1]["step"],
        "wall_s": q["process_wall_s"],
        "overhead_s": max(0, q["process_wall_s"] - a[-1]["step"] * dt),
        "result_sha256": sha(folder / "result.json"),
        "timing_sha256": sha(folder / "timing.jsonl"),
    }


def price(qsgs):
    v = ext.price()
    v.update(
        schema="g7-trt-gpu-capacity-v2",
        policy_sha256=sha(v2.SPEC),
        third_eligible=False,
        offers=[],
        QSGS_H256_v1=qsgs["v1_passed"],
        QSGS_H256_v2=qsgs["passed"],
    )
    paired = ext.verified_device(TARGET)
    if not v["H256_eligible"] or not qsgs["passed"] or not paired:
        v["reason"] = "Paired v2 verification is pending or failed"
        return v
    rspm = get(paired / "comparison.json")
    if rspm["id"] != v2.CONFIG["prospective_id"] or rspm["policy_sha256"] != sha(
        v2.SPEC
    ):
        raise ValueError("Prospective v2 verification source differs")
    tr = [
        observed_trace(ext.GPU / "h256/attempt-001", qsgs["passed"]),
        ext.trace(paired),
    ]
    speeds = [qsgs["inclusive_speedup"], rspm["cpu_process_wall_s"] / tr[1]["wall_s"]]
    eligible = (
        min(speeds) >= get(ext.SPEC)["third"]["minimum_matched_H256_inclusive_speedup"]
    )
    slower = max(tr, key=lambda x: x["seconds_per_step"])
    overhead = max(v["GPU_H128"]["overhead_s"], *(t["overhead_s"] for t in tr))
    v.update(
        H256_inclusive_speedup=min(speeds),
        H256_paired_speedups=speeds,
        GPU_H256=slower,
        GPU_H256_both=tr,
        third_eligible=eligible,
        RSPM_H256_v1=rspm["v1_passed"],
        RSPM_H256_v2=rspm["passed"],
        reason="Both geometries passed v2"
        if eligible
        else "Insufficient matched inclusive speedup",
    )
    if eligible:
        for row in get(ext.ROOT / "data/metadata/g7_controls.json")["rows"]:
            p = ext.CPU / row["id"] / "H256/result.json"
            if p.exists() and (r := get(p))["status"] == "passed":
                for h in (384, 512):
                    o = ext.offer(r["step"], h, slower, overhead, 1.0)
                    v["offers"].append(
                        {
                            "id": row["id"],
                            **o,
                            "within_per_job_max": o["reserve_s"]
                            <= get(ext.SPEC)["third"]["per_job_max_s"],
                        }
                    )
    return v


def run(action, reserve, sample, retry):
    q = known()
    if RETRO.exists() and get(RETRO) != q:
        raise ValueError("Retrospective v2 receipt differs")
    if not RETRO.exists():
        save(RETRO, q)
    if action == "retro":
        print(RETRO, q["v1_passed"], q["passed"])
        return q["passed"]
    capacity = price(q)
    save(REPORT, capacity)
    if action == "price":
        print(REPORT, capacity["third_eligible"])
        return True
    if (
        reserve is None
        or reserve < 0
        or not (ext.CPU.parent / "kinetic_gpu_slot_reserved.json").exists()
    ):
        raise ValueError("Primary numerical slot and explicit reserve required")
    if action == "third":
        with (
            patch.object(ext, "price", lambda: capacity),
            patch.object(ext, "REPORT", REPORT),
        ):
            return ext.run("third", sample, reserve, retry)
    if not q["passed"] or not capacity["H256_eligible"]:
        raise ValueError("Retrospective H256 v2 and original H128 bridge required")
    cpu = ext.trace(ext.CPU / v2.CONFIG["prospective_id"] / "H256")
    trace = observed_trace(ext.GPU / "h256/attempt-001", q["passed"])
    prediction = math.ceil(
        1.25 * (trace["overhead_s"] + cpu["last_step"] * trace["seconds_per_step"])
    )
    if prediction > v2.CONFIG["stages"][TARGET]["hard_seconds"]:
        raise ValueError("Prospective H256 estimated reservation exceeds 240 s")
    with (
        patch.object(ext.queue, "SPEC", v2.SPEC),
        patch.object(ext.queue, "WORKER", WORKER),
    ):
        return ext.queue.dispatch(TARGET, retry, reserve)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["retro", "price", "prospective", "third"])
    p.add_argument("--reserve-reference-s", type=float)
    p.add_argument("--id")
    p.add_argument("--retry-after-fix", action="store_true")
    args = p.parse_args()
    sys.exit(
        0
        if run(args.action, args.reserve_reference_s, args.id, args.retry_after_fix)
        else 1
    )
