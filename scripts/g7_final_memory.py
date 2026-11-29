"""Measure the conditional x16 reference reservation after all numerical workers finish."""

import argparse
import datetime as dt
import subprocess
import sys

from filelock import FileLock
from g7_reference_queue import OUT, ROOT, free_physical, read, save
from g7_refinement_receipt import one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--after-adaptive", action="store_true", required=True)
    p.parse_args()
    allocation = ROOT / "data/metadata/g7_refine8_all_expanded.json"
    if not allocation.is_file():
        allocation = OUT / "embargo" / allocation.name
    if not allocation.exists():
        raise ValueError("Complete and register secondary x8 enrollment first")
    if any((OUT / "work").iterdir()):
        raise ValueError("Workers or unresolved output active in scratch")
    with FileLock(str(OUT / "queue.lock"), timeout=0):
        mem = free_physical()
        reserve = 4 * 1024**3
        panel = read(ROOT / "data/metadata/g7_train_mesh_panel.json")["rows"]
        ids = {r["id"]: r for r in panel}
        test = read(ROOT / "reports/g7_training_mesh_x8.json")
        candidates = []
        for r in test["rows"]:
            if max(abs(r["R_relative_change"]), r["common_core_relative_L2"]) <= 0.05:
                continue
            jid = r["id"]
            before = r["levels"]["8"]["rss_peak_B"]
            candidates.append(
                {
                    "id": jid,
                    "clearance_native_px": ids[jid]["clearance_px"],
                    "factor8_peak_B": before,
                    "factor16_reserved_B": 8 * before,
                    "ram_reservation_fits": 8 * before + reserve <= mem,
                }
            )
        candidates.sort(key=lambda x: (x["clearance_native_px"], x["id"]))
        by_type = {}
        for result in OUT.rglob("result.json"):
            by_type.setdefault(result.relative_to(OUT).parts[0], 0.0)
            by_type[result.relative_to(OUT).parts[0]] += read(result)["process_wall_s"]
        cap = 1800
        budget = min(
            24 * 3600 - 3969.592 - sum(by_type.values()),
            6 * 3600
            - 177.501
            - sum(v for k, v in by_type.items() if k not in ("labels", "refine4")),
        )
        selected = candidates[0]
        receipt = {
            "checked_local_time": dt.datetime.now().astimezone().isoformat(),
            "available_physical_B": mem,
            "retained_reserve_B": reserve,
            "candidates": candidates,
            "selected_id": selected["id"],
            "budget_remaining_s": budget,
            "single_worker_cap_s": cap,
            "policy": "Select narrowest unresolved original training extreme using native clearance, ID tiebreak. Reserve eight times that case's x8 peak plus 4 GiB of physical memory.",
            "execution": "pending"
            if selected["ram_reservation_fits"] and cap <= budget
            else "reservation_insufficient",
        }
        file = ROOT / "reports/g7_final_x16_reservation.json"
        save(file, receipt)
    if receipt["execution"] == "pending":
        subprocess.run(
            [
                sys.executable,
                "scripts/g7_reference_queue.py",
                "train_mesh",
                "--factor",
                "16",
                "--jobs",
                "1",
                "--ids",
                selected["id"],
                "--cap",
                str(cap),
            ],
            cwd=ROOT,
            check=True,
        )
        measured = one(ids[selected["id"]], 16)
        receipt["execution"] = measured["levels"]["16"]["status"]
        receipt["measurement"] = measured
        save(file, receipt)
    print(
        receipt["execution"],
        selected["id"],
        mem,
        selected["factor16_reserved_B"],
        budget,
    )


if __name__ == "__main__":
    main()
