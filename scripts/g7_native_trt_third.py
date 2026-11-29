"""Price the optional third native kinetic mesh from measured H256 updates."""

import math

from filelock import FileLock
from g7_native_trt_queue import BASE, OUT, ROOT, job_folder, read, remaining, save, wave


def forecast(row, height):
    folder = job_folder(row, 256)
    result = read(folder / "result.json")
    import json

    trace = [
        json.loads(line) for line in (folder / "timing.jsonl").read_bytes().splitlines()
    ]
    if len(trace) < 2 or trace[-1]["step"] > result["step"]:
        raise ValueError("Terminal H256 throughput trace missing")
    a, b = trace[0], trace[-1]
    t_per_step = (b["elapsed_s"] - a["elapsed_s"]) / (b["step"] - a["step"])
    overhead = max(0.0, a["elapsed_s"] - t_per_step * a["step"])
    ratio = height / 256
    minimum = 6500 * (height // 32) ** 2
    expected = max(minimum, math.ceil(result["step"] * ratio**2))
    step_time = t_per_step * ratio**2
    return {
        "id": row["id"],
        "H": height,
        "source_H256_steps": result["step"],
        "source_H256_s_per_step": t_per_step,
        "source_H256_nonstepping_s": overhead,
        "grid_sites": (5 * height // 4) * height,
        "minimum_steps": minimum,
        "estimated_steps": expected,
        "forecast_s_per_step": step_time,
        "estimated_minimum_horizon_s": overhead + minimum * step_time,
        "estimated_worker_s": overhead + expected * step_time,
        "reserve_s": math.ceil(1.25 * (overhead + expected * step_time)),
    }


def main():
    import time

    while (OUT / "kinetic_third_pending_coordination.json").is_file():
        time.sleep(5)
    assignment = BASE / "third_backend_assignment.json"
    if assignment.is_file():
        from g7_trt_joint_execute import run_joint

        run_joint(assignment)
        return
    if not (BASE / "h256_decisions.json").is_file():
        raise ValueError("H256 decision ledger required")
    rows = read(ROOT / "data/metadata/g7_controls.json")["rows"]
    final = BASE / "third_grid_pricing.json"
    with FileLock(str(OUT / "queue.lock"), timeout=0):
        if final.exists() and read(final).get("complete"):
            print("Existing complete third-grid ledger retained")
            return
        eligible = [
            r
            for r in rows
            if (job_folder(r, 256) / "result.json").is_file()
            and read(job_folder(r, 256) / "result.json")["status"] == "passed"
        ]
        all_costs = {str(h): [forecast(r, h) for r in eligible] for h in (384, 512)}
        left = min(remaining())
        choice = (
            512
            if all_costs["512"]
            and sum(v["reserve_s"] for v in all_costs["512"]) + 5 <= left
            else 384
        )
        selected = {r["id"]: r for r in rows}
        offers = {r["id"]: r for r in all_costs[str(choice)]}
        ordered = sorted(offers, key=lambda i: (offers[i]["reserve_s"], i))
        if ordered:
            top = ordered[0]
            narrow = lambda i: selected[i]["metrics"]["128"]["clearance_px"] <= 2
            different = [i for i in ordered[1:] if narrow(i) != narrow(top)]
            if different:
                ordered = [top, different[0]] + [
                    i for i in ordered if i not in (top, different[0])
                ]
        obj = {
            "complete": False,
            "selected_H": choice,
            "initial_feasibility_s": left,
            "forecasts": all_costs,
            "H256_ineligible": [r["id"] for r in rows if r not in eligible],
            "order": ordered,
            "decisions": [],
        }
        if final.exists():
            old = read(final)
            if old["forecasts"] != all_costs:
                raise ValueError("Prior third-grid forecast changed")
            obj = old
            choice = obj["selected_H"]
            ordered = obj["order"]
            offers = {r["id"]: r for r in all_costs[str(choice)]}
        else:
            save(final, obj)
        done = {r["id"] for r in obj["decisions"]}
        pending = [i for i in ordered if i not in done]
        while pending:
            left = min(remaining())
            factor = max(
                [1.0]
                + [
                    r["actual_s"] / offers[r["id"]]["estimated_worker_s"]
                    for r in obj["decisions"]
                    if r.get("kinetic_status") == "passed"
                ]
            )
            batch = []
            caps = {}
            used = 0
            allowed = (
                1
                if (OUT / "kinetic_gpu_slot_reserved.json").is_file()
                or not any(
                    r.get("kinetic_status") == "passed" for r in obj["decisions"]
                )
                else 2
            )
            while pending and len(batch) < allowed:
                i = pending[0]
                cap = math.ceil(factor * offers[i]["reserve_s"])
                found = (job_folder(selected[i], choice) / "result.json").exists()
                added = 0 if found else cap
                if used + added + 5 > left and batch:
                    break
                pending.pop(0)
                if added + 5 > left:
                    obj["decisions"].append(
                        {
                            "id": i,
                            "decision": "resource_reservation_exceeded",
                            "reserve_s": cap,
                            "available_s": left,
                        }
                    )
                    continue
                batch.append(selected[i])
                caps[i] = cap
                used += added
            if batch:
                for result in wave(batch, choice, caps):
                    obj["decisions"].append(
                        {
                            "id": result["id"],
                            "decision": result["status"],
                            "kinetic_status": result.get("kinetic_status"),
                            "reserve_s": result["worker_cap_s"],
                            "actual_s": result["process_wall_s"],
                            "available_before_wave_s": left,
                        }
                    )
            save(final, obj)
        obj["complete"] = True
        save(final, obj)
        print("Third-grid estimates and outcomes", obj["selected_H"], obj["decisions"])


if __name__ == "__main__":
    main()
