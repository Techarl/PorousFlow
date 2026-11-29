"""Verify the control evidence, allocation and main meter for secondary TRT labels."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "artifacts/g7_reference"
ORDERS = REF / "trt_secondary_orders"
PANEL = ROOT / "data/metadata/g7_trt_secondary_panel.json"
PROTOCOL = ROOT / "research/g7_trt_secondary_panel.md"
CONTROLS = ROOT / "data/metadata/g7_controls.json"
SPLIT = ROOT / "data/metadata/g7_split_expanded_024.json"
FORMAL = ROOT / "reports/g7_native_trt_bridge.json"
FOLLOW = ROOT / "reports/g7_native_trt_followup.json"
SCOPE = {
    "production": "trt_secondary_labels",
    "feasibility": "trt_secondary_feasibility",
}
PREFIX = {"production": [2, 4, 8, 12], "feasibility": [1]}
PANEL_HASH = "6916dbaa8fafa43c802ead70dcb2c633e861fe4bf6e15e921bcbdb8c7a7c32e7"
PROTOCOL_HASH = "a633bddd0bf1b3d311d7c9f13fe8d023237f9a7a8334ed93e2a8d84e8b07ccdc"
PHYSICS_HASH = "ef1671b16f798adf0742773c925dc152975fbfbc9738ac7e545b1364c501b642"


def read(path):
    return json.loads(path.read_bytes())


def sha(path, lf=False):
    if lf:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def manifest():
    if sha(PANEL, True) != PANEL_HASH or sha(PROTOCOL, True) != PROTOCOL_HASH:
        raise ValueError("Frozen enrollment or protocol changed")
    panel = read(PANEL)
    if (
        sha(CONTROLS, True) != panel["controls_sha256_lf"]
        or sha(SPLIT, True) != panel["split_sha256_lf"]
    ):
        raise ValueError("Parent geometry enrollment changed")
    return panel


def supported(pair, lo, hi):
    return bool(
        pair
        and all(
            r and r.get("kinetic_status") == r.get("status") == "passed"
            for r in (lo, hi)
        )
        and pair.get("both_pass_physics") is True
        and pair.get("both_below_five_percent") is True
        and abs(pair["R_relative_change"]) <= 0.05
        and 0 <= pair["common_core_relative_L2"] <= 0.05
    )


def decision(panel):
    if not FORMAL.is_file() or not (formal := read(FORMAL)).get("terminal"):
        return {"mode": "pending", "reason": "formal five-control study open"}
    five = {r["id"]: r["mask_sha256"] for r in read(CONTROLS)["rows"]}
    rows = formal["rows"]
    third = formal["third_grid_decisions"]
    if (
        len(rows) != len(five)
        or len(five) != 5
        or {r["id"]: r["mask_sha256"] for r in rows} != five
        or formal["bridge_protocol_sha256_lf"] != PHYSICS_HASH
        or third.get("complete") is not True
    ):
        raise ValueError("Incomplete or incompatible terminal control evidence")
    third_h = third["selected_H"]
    if third_h not in (384, 512):
        raise ValueError("Unregistered common height")
    sources = {"formal_sha256_lf": sha(FORMAL, True)}
    attempted, evidence = [], {}

    def inspect(lo, hi, cases):
        matches = {}
        for ident, low, high, pair in cases:
            if high and (high.get("process_wall_s") or 0) > 0:
                attempted.append((lo, hi))
            matches[ident] = {
                "physics_and_mesh": supported(pair, low, high),
                "changes": pair,
            }
        evidence[f"{lo}_to_{hi}"] = matches
        return all(m["physics_and_mesh"] for m in matches.values())

    for lo, hi in [(128, 256), (256, third_h)]:
        key = f"{lo}_to_{hi}"
        if inspect(
            lo,
            hi,
            [
                (
                    r["id"],
                    r["kinetic_levels"].get(str(lo)),
                    r["kinetic_levels"].get(str(hi)),
                    r["trt_adjacent"].get(key),
                )
                for r in rows
            ],
        ):
            return {
                "mode": "production",
                "pair": [lo, hi],
                "sources": sources,
                "controls": evidence,
            }
    if not FOLLOW.is_file():
        return {
            "mode": "pending",
            "reason": "conditional higher-grid study open",
            "controls": evidence,
        }
    follow = read(FOLLOW)
    if (
        follow["source_report_sha256_lf"] != sources["formal_sha256_lf"]
        or follow["source_H"] != third_h
        or not follow["decisions"]["complete"]
        or len(follow["rows"]) != 5
        or {r["id"] for r in follow["rows"]} != set(five)
    ):
        raise ValueError("Conditional receipt does not close the same five controls")
    sources["followup_sha256_lf"] = sha(FOLLOW, True)
    hi = follow["selected_H"]
    if (third_h, hi) not in ((384, 512), (512, 640)):
        raise ValueError("Unregistered refinement")
    old = {r["id"]: r["kinetic_levels"].get(str(third_h)) for r in rows}
    ok = inspect(
        third_h,
        hi,
        [
            (r["id"], old[r["id"]], r.get("worker"), r.get("new_pair"))
            for r in follow["rows"]
        ],
    )
    return {
        "mode": "production" if ok else "feasibility",
        "sources": sources,
        "controls": evidence,
        "pair": [third_h, hi] if ok else list(max(attempted, key=lambda x: x[1])),
    }


def stages(panel, mode, prefix, pair):
    levels = [pair[0]] if mode == "production" else pair
    caps = PREFIX[mode]
    idx = caps.index(prefix)
    prior = caps[idx - 1] if idx else 0
    rows = sorted(
        (r for r in panel["rows"] if prior < r["role_rank"] <= prefix),
        key=lambda r: (r["role_rank"], panel["role_order"].index(r["split"])),
    )
    return {
        f"secondary-{mode}-{r['id']}-h{h}": {
            **{
                k: r[k]
                for k in (
                    "id",
                    "group_id",
                    "mask_path",
                    "mask_sha256",
                    "role_rank",
                    "split",
                )
            },
            "H": h,
        }
        for r in rows
        for h in levels
    }


def order_path(mode, prefix):
    if prefix not in PREFIX[mode]:
        raise ValueError("Unregistered population prefix")
    return ORDERS / f"{mode}-prefix-{prefix:02d}.json"


def previous_receipts(mode, n):
    pos = PREFIX[mode].index(n)
    if not pos:
        return {}
    previous = order_path(mode, PREFIX[mode][pos - 1])
    prior = checked_order(previous)
    sources = {previous.name: sha(previous, True)}
    for k in prior["stages"]:
        records = sorted((REF / SCOPE[mode] / k).glob("attempt-*/result.json"))
        if not records:
            raise ValueError("Earlier balanced increment still open")
        receipt = records[-1]
        sources[receipt.relative_to(REF).as_posix()] = sha(receipt, True)
    return sources


def checked_order(path):
    order = read(path)
    mode, n = order["mode"], order["prefix"]
    if path.resolve() != order_path(mode, n).resolve():
        raise ValueError("Unregistered order path")
    panel = manifest()
    gate = decision(panel)
    if (
        order["schema"] != "g7-secondary-order-v1"
        or mode != gate["mode"]
        or order["gate"] != gate
        or order["panel_sha256_lf"] != PANEL_HASH
        or order["protocol_sha256_lf"] != PROTOCOL_HASH
        or order["split_sha256_lf"] != panel["split_sha256_lf"]
    ):
        raise ValueError("Order does not match frozen control and geometry evidence")
    enrolled = stages(panel, mode, n, gate["pair"])
    if list(order["stages"]) != list(enrolled):
        raise ValueError("Wrong balanced prefix, geometry or mesh")
    for k, row in enrolled.items():
        job = order["stages"][k]
        if (
            any(job[name] != v for name, v in row.items())
            or not math.isfinite(job["hard_seconds"])
            or job["hard_seconds"] <= 0
        ):
            raise ValueError("Wrong admitted job")
    raw = order["stages"].values()
    needed = sum(j["hard_seconds"] + 10 for j in raw)
    storage = sum(j["space_B"] for j in raw)
    b = order["balances"]
    if (
        order["previous_receipts_sha256_lf"] != previous_receipts(mode, n)
        or order["funded_seconds"] != needed
        or order["reserved_space_B"] != storage
        or storage <= 0
        or not all(
            needed <= b[k]
            for k in (
                "numerical_after_reserve_s",
                "gpu_after_reserve_s",
                "remaining_elapsed_s",
            )
        )
        or not 0 <= storage <= b["disk_after_reserve_B"]
        or not 0 <= b["download_remaining_B"]
        or order["input_download_bytes"] != 0
    ):
        raise ValueError(
            "Incomplete earlier cohort or incorrect full-increment resource reservation"
        )
    return order


def verify_stamp(result_path, job, mode, *, require_meter=True):
    stamp = job["secondary_accounting"]
    path = order_path(mode, stamp["prefix"])
    order = checked_order(path)
    stage = job["stage"]
    entry = order["stages"][stage]
    if sha(ROOT / entry["mask_path"]) != entry["mask_sha256"]:
        raise ValueError("Admitted native mask differs from the frozen geometry")
    folder = Path(result_path).resolve().parent
    if (
        order["mode"] != mode
        or folder.parent != REF / SCOPE[mode] / stage
        or folder.name != f"attempt-{job['attempt']:03d}"
        or sha(path, True) != stamp["order_sha256_lf"]
        or job["sources"][path.name] != sha(path)
        or stamp
        != {
            "mode": mode,
            "prefix": order["prefix"],
            "order_sha256_lf": sha(path, True),
            "id": entry["id"],
            "H": entry["H"],
            "mask_sha256": entry["mask_sha256"],
        }
        or job["hard_seconds"] != entry["hard_seconds"]
        or job["meter_stage"] != "reference-kinetic-gpu-" + stage
        or not (0 < order["issued_unix"] <= job["allocation_start"])
    ):
        raise ValueError("Secondary attempt is not bound to a qualified allocation")
    if require_meter:
        dispatch = read(folder / "dispatch.json")
        if any(
            dispatch[k] != job[k]
            for k in (
                "secondary_accounting",
                "stage",
                "attempt",
                "sources",
                "allocation_start",
                "meter_path",
                "launcher_pid",
                "meter_stage",
            )
        ):
            raise ValueError("Terminal allocation differs from original dispatch")
        meter = (ROOT / job["meter_path"]).resolve()
        m = read(meter)
        if (
            meter.parent != ROOT / "artifacts/g7_models/gpu_jobs"
            or m["stage"] != job["meter_stage"]
            or m["pid"] != job["launcher_pid"]
            or m["start"] < job["allocation_start"]
            or m["status"] == "running"
            or not math.isclose(job["process_wall_s"], m["wall_seconds"], abs_tol=1e-7)
        ):
            raise ValueError("Unmatched central numerical/GPU ledger")
    return entry


def verified_production(result_path, job):
    """An absent, failed validation or renamed budget category consumes the feasibility allowance."""
    if Path(result_path).resolve().parent.parent.parent != REF / SCOPE["production"]:
        return False
    try:
        verify_stamp(result_path, job, "production")
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration):
        return False
    return True
