"""Price a prospective fourth native kinetic grid using observed formal third-level work."""

import argparse
import itertools
import json
import math

from g7_native_trt_queue import BASE, ROOT, mac, read, remaining, save

SPEC = ROOT / "data/metadata/g7_trt_conditional_next_grid.json"
REPORT = ROOT / "reports/g7_native_trt_bridge.json"
ASSIGN = BASE / "next_backend_assignment.json"


def speed(case):
    folder = ROOT / case["folder"]
    times = [json.loads(v) for v in (folder / "timing.jsonl").read_bytes().splitlines()]
    a, b = times[0], times[-1]
    dt = (b["elapsed_s"] - a["elapsed_s"]) / (b["step"] - a["step"])
    if dt <= 0 or case["step"] != b["step"]:
        raise ValueError("Actual terminal timing evidence required")
    return {
        "folder": case["folder"],
        "s_per_update": dt,
        "nonstepping_s": max(0.0, case["process_wall_s"] - dt * case["step"]),
        "timing_sha256": mac.sha(folder / "timing.jsonl"),
        "result_sha256": mac.sha(folder / "result.json"),
    }


def forecast(row, third, target, device_samples):
    case = row["kinetic_levels"][str(third)]
    observed = speed(case)
    ratio = target / third
    steps = max(6500 * (target // 32) ** 2, math.ceil(case["step"] * ratio**2))
    result = {}
    for backend, samples in device_samples.items():
        pool = [observed] if case["backend"] == backend else samples
        if not pool:
            continue
        dt = max(s["s_per_update"] for s in pool) * ratio**2
        overhead = max(s["nonstepping_s"] for s in pool)
        expected = overhead + dt * steps
        result[backend] = {
            "id": row["id"],
            "H": target,
            "source_H": third,
            "source_backend": case["backend"],
            "source_actual_steps": case["step"],
            "source_folder": case["folder"],
            "source_fields_sha256": case["fields_sha256"],
            "source_common_fields_sha256": case["common_fields_sha256"],
            "source_result_sha256": observed["result_sha256"],
            "source_timing_sha256": observed["timing_sha256"],
            "device_timing_sources": pool,
            "estimated_steps": steps,
            "estimated_s_per_update": dt,
            "estimated_worker_s": expected,
            "expected_worker_s": expected,
            "reserve_s": math.ceil(1.25 * expected),
            "within_per_job_max": math.ceil(1.25 * expected) <= 1800,
        }
    return result


def make(gpu_s, override, review):
    prior = read(REPORT)
    if not prior["terminal"]:
        raise ValueError("Frozen formal third-grid receipt required")
    third = prior["third_grid_decisions"]["selected_H"]
    target = third + 128
    key = f"256_to_{third}"
    device_samples = {"cpu": [], "gpu": []}
    for row in prior["rows"]:
        case = row["kinetic_levels"].get(str(third), {})
        if case.get("status") == "passed":
            device_samples[case["backend"]].append(speed(case))
    qualification = {}
    offers = {}
    for row in prior["rows"]:
        ident = row["id"]
        pair = row["trt_adjacent"].get(key)
        triggered = bool(
            pair and pair["both_pass_physics"] and not pair["both_below_five_percent"]
        )
        qualification[ident] = {
            "triggered": triggered,
            "formal_pair": pair,
            "clearance_px": row["clearance_native_px"],
        }
        if triggered:
            offers[ident] = forecast(row, third, target, device_samples)

    def eligible(o, b):
        return b == "cpu" or (
            gpu_s > 0
            and (o["within_per_job_max"] or (review and o["reserve_s"] <= override))
        )

    permitted = {
        i: {b: o for b, o in devices.items() if eligible(o, b)}
        for i, devices in offers.items()
    }
    order = sorted(
        offers,
        key=lambda i: (
            qualification[i]["clearance_px"] > 2,
            min([o["reserve_s"] for o in permitted[i].values()] or [math.inf]),
            i,
        ),
    )
    left = min(remaining())
    best = None
    for states in itertools.product(
        *[tuple(permitted[i]) + ("deferred",) for i in order]
    ):
        assigned = []
        gcost = 0
        total = 0
        for i, b in zip(order, states, strict=True):
            if b == "deferred":
                a = {
                    "id": i,
                    "backend": b,
                    "reserve_s": 0,
                    "reason": "observed_reservation_exceeds_available_budget",
                }
            else:
                o = permitted[i][b]
                a = {**o, "backend": b}
                total += o["reserve_s"]
                if b == "gpu":
                    gcost += o["reserve_s"]
                    if review:
                        a["reservation_warning_override"] = {
                            "max_seconds": override,
                            "evidence": "Funded native third-grid timing and actual horizon",
                            "budget_review": review,
                        }
            assigned.append(a)
        if total + 5 > left or gcost > gpu_s:
            continue
        funded = tuple(b != "deferred" for b in states)
        score = (-sum(funded), tuple(not x for x in funded), total, gcost, states)
        if best is None or score < best[0]:
            best = (score, assigned, total, gcost)
    if best is None:
        raise ValueError("Insufficient budget even to close numerical ledger")
    for i, r in qualification.items():
        if not r["triggered"]:
            best[1].append(
                {
                    "id": i,
                    "backend": "deferred",
                    "reserve_s": 0,
                    "reason": "formal_pair_does_not_trigger",
                }
            )
    return {
        "schema": "g7-trt-next-backends-v1",
        "source_H": third,
        "selected_H": target,
        "source_report_sha256_lf": mac.digest_text(REPORT),
        "policy_sha256_lf": mac.digest_text(SPEC),
        "available_shared_s": left,
        "authorized_gpu_s": gpu_s,
        "order": order,
        "qualification": qualification,
        "all_offers": offers,
        "assignments": best[1],
        "total_reserved_s": best[2],
        "gpu_reserved_s": best[3],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu-budget-s", type=float, required=True)
    cli.add_argument("--gpu-per-job-warning-override-s", type=int, default=0)
    cli.add_argument("--budget-review", default="")
    cli.add_argument("--freeze", action="store_true")
    a = cli.parse_args()
    if a.gpu_budget_s < 0 or bool(a.gpu_per_job_warning_override_s) != bool(
        a.budget_review
    ):
        cli.error(
            "Provide a nonnegative allowance and a documented, bounded override if applicable"
        )
    plan = make(a.gpu_budget_s, a.gpu_per_job_warning_override_s, a.budget_review)
    path = ASSIGN if a.freeze else BASE / "next_pricing_preview.json"
    if a.freeze and path.exists():
        raise ValueError("Supplemental level already assigned")
    save(path, plan)
    print(
        plan["selected_H"],
        [(r["id"], r["backend"], r["reserve_s"]) for r in plan["assignments"]],
        plan["total_reserved_s"],
        plan["gpu_reserved_s"],
    )
