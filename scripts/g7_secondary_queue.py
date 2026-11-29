"""Price, reserve or dispatch one registered secondary TRT job at a time."""

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import g7_kinetic_gpu_queue as queue
import g7_resources
import g7_secondary_accounting as a
from filelock import FileLock
from g7_kinetic_gpu_extension import trace
from g7_reference_queue import free_physical
from g7_side_job import save
from g7_trt_gpu_v2 import known, price
from g7_trt_upper_gpu import funding

WORKER = Path(__file__).with_name("g7_secondary_worker.py")


def source_hashes():
    names = (
        "g7_secondary_accounting",
        "g7_secondary_queue",
        "g7_secondary_worker",
        "g7_kinetic_gpu_queue",
        "g7_kinetic_gpu_worker",
        "g7_kinetic_gpu_extension_worker",
        "g7_trt_gpu_v2_worker",
        "g7_kinetic_nvcc",
        "g7_native_trt_worker",
        "g6_reference",
    )
    return {k + ".py": a.sha(WORKER.with_name(k + ".py"), True) for k in names}


def immutable(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf8", newline="\n"
    ) as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    tmp = Path(f.name)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def priced(h):
    cap_path = a.ROOT / "reports/g7_trt_gpu_capacity_v2.json"
    v = a.read(cap_path)
    checked = price(known())
    for k in (
        "third_eligible",
        "QSGS_H256_v2",
        "RSPM_H256_v2",
        "GPU_H128",
        "GPU_H256_both",
    ):
        if v[k] != checked[k]:
            raise ValueError(
                "Published device capacity does not reproduce from the measured controls"
            )
    if not (v["third_eligible"] and v["QSGS_H256_v2"] and v["RSPM_H256_v2"]):
        raise ValueError("No two-shape FP64 GPU qualification")
    sources = [(128, v["GPU_H128"]), *((256, r) for r in v["GPU_H256_both"])]
    spatial_storage = [
        (256, f)
        for f in (a.REF / "kinetic_gpu").glob("h256*/attempt-*")
        if (f / "fields.npz").is_file()
    ]
    monitors = [13]
    for file in (a.FORMAL, a.FOLLOW):
        if not file.exists():
            continue
        for row in a.read(file)["rows"]:
            levels = (
                row.get("kinetic_levels", {})
                if file == a.FORMAL
                else {str(a.read(file)["selected_H"]): row.get("worker")}
            )
            for key, result in levels.items():
                if not result or not result.get("step"):
                    continue
                mesh = int(key)
                monitors.append(math.ceil(result["step"] / (500 * (mesh // 32) ** 2)))
                folder = a.ROOT / result["folder"]
                if (folder / "fields.npz").is_file():
                    spatial_storage.append((mesh, folder))
                if (
                    folder.is_relative_to(a.REF / "kinetic_gpu")
                    and result["status"] == "passed"
                ):
                    sources.append((mesh, trace(folder)))
    inflated = 0
    for scope in a.SCOPE.values():
        for path in (a.REF / scope).glob(f"*-h{h}/attempt-*/result.json"):
            r = queue.inspect_terminal(path.parent)
            if r.get("status") == "passed":
                sources.append((h, trace(path.parent)))
                spatial_storage.append((h, path.parent))
            else:
                inflated = max(inflated, r["process_wall_s"])
    near = min((abs(math.log(h / z)), z) for z, _ in sources)[1]
    rates = [val for z, val in sources if z == near]
    windows = max(
        monitors
        + [math.ceil(x["last_step"] / (500 * (near // 32) ** 2)) for x in rates]
    )
    dt = max(x["seconds_per_step"] for x in rates) * (h / near) ** 2
    overhead = max(r["overhead_s"] for _, r in sources)
    steps = 500 * (h // 32) ** 2 * windows
    bare = max(overhead + steps * dt, inflated)
    storage = max(
        max(1, (h / mesh) ** 2)
        * sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        for mesh, folder in spatial_storage
    )
    return {
        "H": h,
        "source_H": near,
        "expected_steps": steps,
        "windows": windows,
        "expected_seconds": bare,
        "hard_seconds": math.ceil(1.25 * bare),
        "space_B": math.ceil(3 * storage),
        "timings": rates,
        "gpu_qualification_sha256_lf": a.sha(cap_path, True),
    }


def balance(mode, other_ref, other_gpu):
    if not all(math.isfinite(x) and x >= 0 for x in (other_ref, other_gpu)):
        raise ValueError("Nonnegative finite reservations required")
    # Refresh product and download counters including worktree copies before a financial reservation.
    g7_resources.main()
    live = a.read(g7_resources.REPORT)
    b = funding(other_ref, other_gpu)
    qual, total = queue.remaining()
    b["numerical_after_reserve_s"] = (
        min(qual, total) if mode == "feasibility" else total
    ) - other_ref
    b["production_and_qualification_remaining_s"] = total
    b["qualification_remaining_s"] = qual
    b["disk_after_reserve_B"] = min(
        shutil.disk_usage(a.ROOT).free - 2 * 1024**3,
        live["remaining_bytes"]["products_with_full_primary_git_charge"],
    )
    b["download_remaining_B"] = live["remaining_bytes"]["downloaded"]
    b["other_reference_reserved_s"], b["other_gpu_reserved_s"] = other_ref, other_gpu
    return b


def terminal(mode, key):
    base = a.REF / a.SCOPE[mode] / key
    attempts = sorted(base.glob("attempt-*"))
    if not attempts:
        return None
    out = attempts[-1]
    if not (out / "result.json").is_file():
        return {"status": "in_progress", "folder": str(out)}
    r = queue.inspect_terminal(out)
    a.verify_stamp(out / "result.json", r, mode)
    return r


def need(rows):
    if not rows:
        return 0, 0
    return sum(r["hard_seconds"] + 10 for r in rows), sum(r["space_B"] for r in rows)


def fits(b, cost, space):
    return (
        cost
        <= min(
            b[k]
            for k in (
                "numerical_after_reserve_s",
                "gpu_after_reserve_s",
                "remaining_elapsed_s",
            )
        )
        and space <= b["disk_after_reserve_B"]
        and b["download_remaining_B"] >= 0
    )


def execute(action, n, ref, gpu):
    panel = a.manifest()
    gate = a.decision(panel)
    if action == "status":
        print(json.dumps(gate, indent=2))
        return
    mode = gate["mode"]
    if mode == "pending":
        raise ValueError(gate["reason"])
    if action == "quote":
        b = balance(mode, ref, gpu)
        prices = {
            h: priced(h)
            for h in (gate["pair"][:1] if mode == "production" else gate["pair"])
        }
        rows, cumulative_s, cumulative_B = [], 0, 0
        for cap in a.PREFIX[mode]:
            tasks = a.stages(panel, mode, cap, gate["pair"])
            pending = [v for k, v in tasks.items() if not terminal(mode, k)]
            sec, volume = need([prices[v["H"]] for v in pending])
            cumulative_s += sec
            cumulative_B += volume
            rows.append(
                {
                    "prefix_per_role": cap,
                    "new_stages": len(pending),
                    "increment_s": sec,
                    "remaining_to_prefix_s": cumulative_s,
                    "remaining_to_prefix_B": cumulative_B,
                    "fits_after_reserves": fits(b, cumulative_s, cumulative_B),
                }
            )
        print(
            json.dumps(
                {
                    "mode": mode,
                    "gate": gate,
                    "balances": b,
                    "prices": prices,
                    "prefixes": rows,
                },
                indent=2,
            )
        )
        return
    path = a.order_path(mode, n)
    a.ORDERS.mkdir(exist_ok=True, parents=True)
    with FileLock(str(a.ORDERS / "admission.lock"), timeout=0):
        plan = a.stages(panel, mode, n, gate["pair"])
        at = a.PREFIX[mode].index(n)
        if at:
            previous = a.checked_order(a.order_path(mode, a.PREFIX[mode][at - 1]))
            if any(
                not (r := terminal(mode, k)) or r["status"] == "in_progress"
                for k in previous["stages"]
            ):
                raise ValueError("Earlier balanced increment still open")
        if action == "reserve" and path.is_file():
            a.checked_order(path)
            print("Existing allocation retained", path)
            return
        if action == "run-next":
            order = a.checked_order(path)
            if order["execution_sources_sha256_lf"] != source_hashes():
                raise ValueError("Executor changed after funding")
            plan = order["stages"]
        histories = {k: terminal(mode, k) for k in plan}
        running = [
            (k, v) for k, v in histories.items() if v and v["status"] == "in_progress"
        ]
        if running:
            k, entry = running[0]
            out = Path(entry["folder"])
            # Original meter lock makes live-worker reaping impossible. A recovered attempt stays terminal.
            queue.recover(out, a.read(out / "dispatch.json"))
            print("Recovered", k)
            return
        pending = {k: v for k, v in plan.items() if not histories[k]}
        if not pending:
            print("Increment complete", path)
            return
        budget = balance(mode, ref, gpu)
        if action == "reserve":
            for job in pending.values():
                if a.sha(a.ROOT / job["mask_path"]) != job["mask_sha256"]:
                    raise ValueError("Changed native mask before reservation")
            prices = {h: priced(h) for h in sorted({v["H"] for v in pending.values()})}
            current = {k: {**v, **prices[v["H"]]} for k, v in pending.items()}
        else:
            # Each increment retains its signed caps; all completed attempts enter the price of the next increment.
            current = pending
        cost, space = need(current.values())
        if not fits(budget, cost, space):
            note = {
                "mode": mode,
                "prefix": n,
                "gate": gate,
                "stages": list(pending),
                "unstarted": list(current.values()),
                "reason": "increment exceeds available reservation",
                "balances": budget,
                "required_seconds": cost,
                "required_B": space,
                "after_partial": any(histories.values()),
            }
            immutable(
                a.ORDERS
                / (
                    "defer-"
                    + path.stem
                    + "-"
                    + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                    + ".json"
                ),
                note,
            )
            print(json.dumps(note, indent=2))
            return 3
        if action == "reserve":
            immutable(
                path,
                {
                    "schema": "g7-secondary-order-v1",
                    "mode": mode,
                    "prefix": n,
                    "gate": gate,
                    "issued_unix": time.time(),
                    "previous_receipts_sha256_lf": a.previous_receipts(mode, n),
                    "panel_sha256_lf": a.PANEL_HASH,
                    "protocol_sha256_lf": a.PROTOCOL_HASH,
                    "split_sha256_lf": panel["split_sha256_lf"],
                    "stages": current,
                    "balances": budget,
                    "funded_seconds": cost,
                    "reserved_space_B": space,
                    "input_download_bytes": 0,
                    "execution_sources_sha256_lf": source_hashes(),
                },
            )
            a.checked_order(path)
            print(path)
            return
        k, job = next(iter(pending.items()))
        if not (a.REF / "kinetic_gpu_slot_reserved.json").is_file():
            raise ValueError(
                "Central two-lane numerical scheduler must reserve the device slot"
            )
        free_vram = (
            int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                ).strip()
            )
            * 1024**2
        )
        memory = 512 * (5 * job["H"] ** 2 // 4) + 512 * 1024**2
        if min(free_vram, free_physical()) < memory:
            raise ValueError(
                f"Insufficient device/host memory for {job['H']}: {memory} bytes reserved"
            )
        stamp = {
            "mode": mode,
            "prefix": n,
            "order_sha256_lf": a.sha(path, True),
            **{f: job[f] for f in ("id", "H", "mask_sha256")},
        }

        def stamped(dest, value):
            if dest.name in ("dispatch.json", "result.json"):
                value["secondary_accounting"] = stamp
            save(dest, value)

        original = queue.remaining

        def solver_balance():
            q, t = original()
            return (q, t) if mode == "feasibility" else (t, t)

        with (
            patch.object(queue, "OUT", a.REF / a.SCOPE[mode]),
            patch.object(queue, "WORKER", WORKER),
            patch.object(queue, "SPEC", path),
            patch.object(queue, "save", stamped),
            patch.object(queue, "remaining", solver_balance),
        ):
            if not queue.dispatch(k, False, ref):
                raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["status", "quote", "reserve", "run-next"])
    p.add_argument("--prefix", type=int)
    p.add_argument("--reserve-reference-s", type=float)
    p.add_argument("--reserve-gpu-s", type=float)
    args = p.parse_args()
    if (args.action in ("reserve", "run-next") and args.prefix is None) or (
        args.action != "status"
        and None in (args.reserve_reference_s, args.reserve_gpu_s)
    ):
        p.error(
            "Supply the registered prefix and both outstanding operator reservations"
        )
    raise SystemExit(
        execute(args.action, args.prefix, args.reserve_reference_s, args.reserve_gpu_s)
    )
