"""Audit the t0 singular monitor in physical units alongside every v1 test."""

import json
import math

import g7_kinetic_gpu_extension_worker as v1
import numpy as np

SPEC = v1.ROOT / "data/metadata/g7_trt_zero_initial_v2.json"
CONFIG = json.loads(SPEC.read_bytes())
G = v1.base.k.G
FLOOR = 1e-30
RTOL = CONFIG["relative_tolerance"]
ATOL = CONFIG["absolute_lattice_pressure_tolerance"]


def initial_evidence(folder, prospective=False):
    record = v1.read(folder / "worker.json")
    if (
        record["code_and_protocol_sha256_lf"] != v1.base.native.fingerprint()
        or record["packages"] != v1.base.k.base.CFG["packages"]
    ):
        raise ValueError(
            "Cannot document the original initializer or monitoring source"
        )
    if prospective:
        obs = v1.read(folder / "initial_taps.json")
        return {
            **obs,
            "provenance": "observed before first step",
            "sha256": v1.base.k.base.sha(folder / "initial_taps.json"),
        }
    site = v1.ROOT / "artifacts/s4_solver/env/Lib/site-packages/lbmpy/lbstep.py"
    src = site.read_text(encoding="utf8")
    expected = "self._data_handling.fill(self.density_data_name, 1.0, value_idx=self.density_data_index,"
    if src.count(expected) != 1:
        raise ValueError(
            "The pinned constructor's exact unit density initialization cannot be verified"
        )
    return {
        "step": 0,
        "upstream_rho_range": [1.0, 1.0],
        "downstream_rho_range": [1.0, 1.0],
        "upstream_pressure": 0.0,
        "downstream_pressure": 0.0,
        "drop": 0.0,
        "provenance": "reconstructed from pinned unit-density constructor and solver pre-step read, constrained independently by initial monitor identities",
        "lbmpy_version": record["packages"]["lbmpy"],
        "lbmpy_lbstep_source_sha256": v1.base.k.base.sha(site),
    }


def is_zero(initial):
    return (
        initial["step"] == 0
        and initial["drop"] == 0
        and initial["upstream_rho_range"] == [1.0, 1.0]
        and initial["downstream_rho_range"] == [1.0, 1.0]
        and initial["upstream_pressure"] == 0
        and initial["downstream_pressure"] == 0
    )


def identity(row, kind):
    observed = row[kind]["drop_change"]
    expected = abs(row["drop"]) / FLOOR
    return math.isfinite(expected) and abs(observed - expected) <= 4 * math.ulp(
        expected
    )


def dimensional(cpu, gpu, c0, g0, first_cpu, first_gpu):
    if not (
        cpu["step"] == gpu["step"] == 160000
        and first_cpu["step"] == first_gpu["step"] == 32000
        and is_zero(c0)
        and is_zero(g0)
    ):
        return None
    if not all(
        identity(r, kind)
        for r, kind in (
            (first_cpu, "changes"),
            (first_gpu, "changes"),
            (cpu, "confirmation"),
            (gpu, "confirmation"),
        )
    ):
        return None
    a, b = cpu["confirmation"], gpu["confirmation"]
    strict_cpu = v1.base.k.stable(a)
    strict_gpu = v1.base.k.stable(b)
    drop_gate_c = a["drop_change"] < G["relative_drop_change"]
    drop_gate_g = b["drop_change"] < G["relative_drop_change"]
    raw = abs(gpu["drop"] - cpu["drop"])
    num = abs(a["drop_change"] - b["drop_change"]) * FLOOR
    scale = abs(cpu["drop"])
    passed = (
        all(math.isfinite(v) and v <= ATOL and v <= RTOL * scale for v in (raw, num))
        and strict_cpu == strict_gpu
        and drop_gate_c == drop_gate_g
    )
    return {
        "cpu_drop_t0": c0["drop"],
        "gpu_drop_t0": g0["drop"],
        "cpu_endpoint_drop": cpu["drop"],
        "gpu_endpoint_drop": gpu["drop"],
        "cpu_original_ratio": a["drop_change"],
        "gpu_original_ratio": b["drop_change"],
        "original_ratio_absolute_difference": abs(a["drop_change"] - b["drop_change"]),
        "endpoint_abs_lattice_pressure": raw,
        "endpoint_relative": raw / scale if scale else None,
        "numerator_abs_lattice_pressure": num,
        "numerator_relative": num / scale if scale else None,
        "absolute_limit_lattice_pressure": ATOL,
        "relative_limit": RTOL,
        "cpu_original_full_confirmation": strict_cpu,
        "gpu_original_full_confirmation": strict_gpu,
        "cpu_original_drop_confirmation": drop_gate_c,
        "gpu_original_drop_confirmation": drop_gate_g,
        "passed": bool(passed),
    }


def audit(cpu, gpu, v1path, observed_gpu=False):
    orig = v1.read(v1path)
    states = [initial_evidence(cpu), initial_evidence(gpu, observed_gpu)]
    history = []
    for p in (cpu, gpu):
        r = v1.read(p / "worker.json")
        for name, key in [
            ("history.jsonl", "history_sha256"),
            ("fields.npz", "fields_sha256"),
            ("common_fields.npz", "common_fields_sha256"),
        ]:
            if v1.base.k.base.sha(p / name) != r[key]:
                raise ValueError("Archived kinetic data changed")
        history.append(
            [
                json.loads(line)
                for line in (p / "history.jsonl").read_bytes().splitlines()
            ]
        )
    with np.load(cpu / "fields.npz", allow_pickle=False) as arrays:
        n = int(arrays["active"].sum())
    rows = v1.compare_histories(cpu, gpu, n)
    if rows != orig["per_window"]:
        raise ValueError("v1 per-window comparison differs from archived v1 output")
    physical = (
        orig["cpu_status"] == orig["gpu_status"] == "passed"
        and orig["cpu_step"] == orig["gpu_step"]
        and orig["same_flags"]
        and orig["same_history_gates"]
        and orig["absolute_mass_difference_per_site"] <= 1e-12
        and all(
            v <= RTOL
            for v in (
                *orig["relative"].values(),
                *orig["raw_arrays_relative_l2"].values(),
            )
        )
    )
    new = []
    for c, g, r in zip(*history, rows, strict=True):
        special = dimensional(c, g, *states, history[0][0], history[1][0])
        if special is None:
            passed = r["passed"]
        else:
            others = [
                v for key, v in r["absolute"].items() if key != "five_drop_change"
            ] + list(r["relative"].values())
            passed = (
                c["step"] == g["step"]
                and c["window_pass"] == g["window_pass"]
                and c["streak"] == g["streak"]
                and c["link_ledger"]["link_counts"] == g["link_ledger"]["link_counts"]
                and r["absolute_mass_per_site"] <= 1e-12
                and r["max_ledger_absolute"] <= 1e-10
                and all(x <= RTOL for x in others)
                and special["passed"]
            )
        new.append(
            {
                "step": c["step"],
                "v1_passed": r["passed"],
                "v2_passed": bool(passed),
                "dimensional_zero_initial": special,
            }
        )
    verified = physical and all(x["v1_passed"] for x in new)
    if verified != orig["passed"]:
        raise ValueError("Could not reproduce aggregate v1 verdict")
    return {
        "passed": bool(physical and all(x["v2_passed"] for x in new)),
        "v1_passed": orig["passed"],
        "unchanged_final_array_and_physics_checks_passed": bool(physical),
        "id": v1.read(cpu / "worker.json")["id"],
        "cpu_t0": states[0],
        "gpu_t0": states[1],
        "cpu_step": orig["cpu_step"],
        "gpu_step": orig["gpu_step"],
        "cpu_process_wall_s": orig["cpu_process_wall_s"],
        "v1_comparison_sha256": v1.base.k.base.sha(v1path),
        "policy_sha256": v1.base.k.base.sha(SPEC),
        "cpu_worker_sha256": v1.base.k.base.sha(cpu / "worker.json"),
        "gpu_worker_sha256": v1.base.k.base.sha(gpu / "worker.json"),
        "per_window": new,
    }
