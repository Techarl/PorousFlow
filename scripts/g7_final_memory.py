"""Screen every observed x8 case and run justified x16 reference checks serially."""

import argparse
import datetime as dt
import math
from collections import Counter

from filelock import FileLock
from g7_reference_queue import (
    OUT,
    ROOT,
    execute,
    free_physical,
    mac,
    production_rows,
    read,
    save,
    task,
)
from g7_refinement_receipt import folder_for, one
from g7_resources import solver_charges


def remaining():
    spec = read(ROOT / "data/metadata/g7_goal_budget.json")
    limits, prior = spec["limits"], spec["prior"]
    feasibility = (
        limits["reference_feasibility_process_h"] * 3600
        - prior["reference_feasibility_s"]
    )
    total = limits["cpu_solver_process_h"] * 3600 - prior["cpu_solver_process_s"]
    for _, job, qualification in solver_charges(OUT):
        total -= job["process_wall_s"]
        if qualification:
            feasibility -= job["process_wall_s"]
    return feasibility, total


def classify(record):
    pair = record["changes"].get("4_to_8")
    if not pair:
        return "no_paired_numerical_field"
    if not pair["both_pass_physics"]:
        return (
            "physics_gate_crossed"
            if record["levels"]["4"]["status"] != record["levels"]["8"]["status"]
            else "both_physics_gates_failed"
        )
    return (
        "within_five_percent"
        if pair["below_five_percent"]
        else "numerically_unresolved"
    )


def inspect(row, scale):
    r = one(row, 8)
    info = r["levels"]["8"]
    change = r["changes"].get("4_to_8", {})
    peak = info.get("rss_peak_B")
    return {
        "id": r["id"],
        "split": r["split"],
        "clearance_native_px": row["metrics"]["128"]["clearance_px"],
        "status4": r["levels"]["4"]["status"],
        "status8": info["status"],
        "class": classify(r),
        "R_signed_change_4_8": change.get("R_relative_change"),
        "core_relative_L2_4_8": change.get("common_core_relative_L2"),
        "x8_fields_sha256": info["fields_sha256"],
        "factor8_peak_B": peak,
        "factor16_reserved_B": 8 * peak if peak else None,
        "worker_cap_s": max(1800, math.ceil(scale * info["process_wall_s"])),
        "execution": "not_eligible",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--after-adaptive", action="store_true", required=True)
    p.parse_args()
    out = ROOT / "reports/g7_final_x16_reservation.json"
    if out.is_file() and read(out).get("complete"):
        print("Previous complete x16 reservations retained")
        return
    allocation = ROOT / "data/metadata/g7_refine8_all_expanded.json"
    rows = read(allocation)["rows"]
    if not (ROOT / "reports/g7_confirmation_lock.json").is_file():
        raise ValueError("Sealed confirmation required")
    unresolved = [
        r["id"]
        for r in rows
        if not (OUT / "refine8" / r["id"] / "x8-nominal" / "result.json").is_file()
        and not (OUT / "refine8_reservations" / (r["id"] + ".json")).is_file()
    ]
    if unresolved:
        raise ValueError(
            "Wait for all funded x8 workers or their recorded resource deferrals"
        )
    split = ROOT / "data/metadata/g7_split_expanded_024.json"
    defs = ROOT / "data/metadata/g7_x16_policy.json"
    registered = {r["id"]: r for r in production_rows(split)}
    policy = read(defs)
    max_ratio = max(read(allocation)["measured_extreme_x8_x4_wall_ratios"])
    prior = "adam-qsgs1-00074"
    reserve = 4 * 1024**3
    reservation_dir = OUT / "refine16_reservations"
    reservation_dir.mkdir(exist_ok=True)
    with FileLock(str(OUT / "queue.lock"), timeout=0):
        if any((OUT / "work").iterdir()):
            raise ValueError("Active worker or unresolved scratch")
        available = free_physical()
        initial_feas, initial_total = remaining()
        panel = [
            inspect(r, max_ratio)
            for r in registered.values()
            if (folder_for(r["id"], 8) / "result.json").is_file()
        ]
        panel.sort(key=lambda x: (x["id"] != prior, x["clearance_native_px"], x["id"]))
        plan = {
            "checked_local_time": dt.datetime.now().astimezone().isoformat(),
            "available_physical_B": available,
            "retained_reserve_B": reserve,
            "selected_id": prior,
            "policy": policy,
            "policy_sha256_lf": mac.digest_text(defs),
            "split_sha256_lf": mac.digest_text(split),
            "feasibility_remaining_initial_s": initial_feas,
            "total_remaining_initial_s": initial_total,
            "measured_extreme_wall_ratio_max": max_ratio,
            "candidates": panel,
            "complete": False,
        }
        save(out, plan)
        for case in panel:
            rec = reservation_dir / (case["id"] + ".json")
            if case["class"] != "numerically_unresolved":
                continue
            done = folder_for(case["id"], 16) / "result.json"
            if rec.is_file() and done.is_file():
                observation = read(rec)
            else:
                if rec.is_file():
                    # An interrupted reservation does not prove capacity now.
                    old = read(rec)
                    prior = reservation_dir / (
                        case["id"]
                        + "-previous-"
                        + str(rec.stat().st_mtime_ns)
                        + ".json"
                    )
                    save(prior, old)
                feas, total = remaining()
                memory = free_physical()
                observation = {
                    "actual_available_B": memory,
                    "physical_reserve_B": reserve,
                    "worker_reservation_B": case["factor16_reserved_B"],
                    "feasibility_remaining_s": feas,
                    "total_remaining_s": total,
                    "worker_cap_s": case["worker_cap_s"],
                    "observed_local_time": dt.datetime.now().astimezone().isoformat(),
                    "ram_fits": case["factor16_reserved_B"] + reserve <= memory,
                    "time_fits": case["worker_cap_s"] <= min(feas, total),
                }
                save(rec, observation)
            case["reservation"] = observation
            if not observation["ram_fits"] or not observation["time_fits"]:
                case["execution"] = "_and_".join(
                    k
                    for k, v in (
                        ("ram_limit", observation["ram_fits"]),
                        ("time_limit", observation["time_fits"]),
                    )
                    if not v
                )
            else:
                # This process owns the only queue lock. Every job uses the same
                # timed subprocess, fingerprints, terminal QC and archived output.
                dest, j = task(registered[case["id"]], 16, "refine16")
                execute((dest, j), cap=case["worker_cap_s"])
                result = one(registered[case["id"]], 16)
                case["measurement"] = result["levels"]["16"]
                case["change_8_to_16"] = result["changes"].get("8_to_16")
                case["execution"] = case["measurement"]["status"]
            save(out, plan)
        plan["complete"] = True
        plan["execution"] = next(r for r in panel if r["id"] == prior)["execution"]
        plan["concluding_feasibility_s"], plan["concluding_total_s"] = remaining()
        plan["classification_counts"] = dict(Counter(r["class"] for r in panel))
        plan["execution_counts"] = dict(Counter(r["execution"] for r in panel))
        save(out, plan)
        print(plan["classification_counts"], plan["execution_counts"])


if __name__ == "__main__":
    main()
