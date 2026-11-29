"""Run independent-lbm-v1. A fresh directory is required for each execution."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data/metadata/independent_lbm_v1.json"
CFG = json.loads(CONFIG.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def peak_rss():
    # PROCESS_MEMORY_COUNTERS on Windows x64, first two DWORDs then SIZE_Ts.
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("peak", ctypes.c_size_t),
            ("other", ctypes.c_size_t * 7),
        ]

    c = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(c), ctypes.sizeof(c)
    ):
        raise ctypes.WinError()
    return c.peak


def flags(case):
    shape = tuple(CFG["cases"][case])
    if case != "B":
        return np.zeros(shape, dtype=bool)
    cfg = CFG["obstacle"]
    path = ROOT / cfg["file"]
    if sha(path) != cfg["sha256"]:
        raise ValueError("Unexpected source file")
    with h5py.File(path) as f:
        if f["name"].asstr()[cfg["row"]] != cfg["id"]:
            raise ValueError("Unexpected geometry ID")
        k = cfg["block"]
        a = (
            f["input/fill"][cfg["row"], 0]
            .reshape(shape[0], k, shape[1], k)
            .mean((1, 3))
            >= cfg["threshold"]
        )
    if (
        hashlib.sha256(a.astype("u1").tobytes()).hexdigest()
        != cfg["native_flag_sha256"]
    ):
        raise ValueError("Frozen obstacle hash mismatch")
    return a


def setup(solid, speed):
    from lbmpy.boundaries import UBB, FixedDensity, NoSlip
    from lbmpy.creationfunctions import LBMConfig
    from lbmpy.enums import Method, Stencil
    from lbmpy.lbstep import LatticeBoltzmannStep
    from lbmpy.stencils import LBStencil
    from pystencils import CreateKernelConfig, Target, make_slice

    p = CFG["solver"]
    method = LBMConfig(
        stencil=LBStencil(Stencil.D2Q9),
        method=Method.TRT,
        compressible=True,
        relaxation_rates=[p["omega_even"], p["omega_odd"]],
    )
    sc = LatticeBoltzmannStep(
        domain_size=solid.shape,
        name="pf_v1",
        periodicity=(False, False),
        lbm_config=method,
        config=CreateKernelConfig(
            target=Target.CPU, data_type="float64", cpu_openmp=False
        ),
    )
    sc.data_handling.fill(
        sc.velocity_data_name,
        speed,
        value_idx=0,
        ghost_layers=True,
        inner_ghost_layers=True,
    )
    sc.set_pdf_fields_from_macroscopic_values()
    b = sc.boundary_handling
    wall = NoSlip()
    b.set_boundary(UBB((speed, 0), dim=2), make_slice[0, :])
    b.set_boundary(FixedDensity(p["rho_out"]), make_slice[-1, :])
    if solid.any():
        padded = np.pad(solid, 1)
        b.set_boundary(
            wall,
            mask_callback=lambda *coords: padded,
            ghost_layers=True,
            inner_ghost_layers=True,
        )
    b.set_boundary(wall, make_slice[:, 0])
    b.set_boundary(wall, make_slice[:, -1])
    actual = sc.data_handling.gather_array(
        b.flag_interface.flag_field_name, ghost_layers=False
    )
    if not np.array_equal((actual & b.get_flag(wall)) > 0, solid):
        raise ValueError("Solver obstacle coordinates differ from frozen raster")
    if not np.allclose(np.asarray(sc.velocity[:, :])[~solid, 0], speed):
        raise ValueError("Initial fluid velocity differs from protocol")
    return sc


def relative(delta, ref):
    return float(np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-30))


def measure(rho, vel, solid, case):
    L, h = solid.shape
    fluid = ~solid
    pressure = (rho - 1) / 3
    profile = np.where(fluid, pressure, 0).sum(1) / fluid.sum(1)
    q = np.where(fluid, rho * vel[:, :, 0], 0).sum(1)
    a, b = (3, L - 4) if case == "B" else (L // 4, 3 * L // 4)
    drop = float(profile[a] - profile[b])
    metrics = {
        "drop": drop,
        "flux_in": float(q[0]),
        "flux_out": float(q[-1]),
        "flux_imbalance": abs(float(q[0] - q[-1])) / max(abs(float(q[0])), 1e-30),
        "mass": float(rho[fluid].sum()),
    }
    if case != "B":
        ux = vel[L // 2, :, 0]
        eta = (np.arange(h) + 0.5) / h
        ubar = ux.mean()
        parabola = 6 * ubar * eta * (1 - eta)
        expected = 12 * CFG["solver"]["nu"] * ubar * (b - np.arange(a, b + 1)) / h**2
        metrics.update(
            profile_error=relative(ux - parabola, parabola),
            line_error=relative(profile[a : b + 1] - profile[b] - expected, expected),
            drop_ratio=float(drop / expected[0]),
        )
    return metrics, profile, q


def changes(current, previous):
    r, u, m = current
    old, v, n = previous
    return {
        "density_change": relative(r - old, r - 1),
        "velocity_change": relative(u - v, u),
        "mass_drift": abs(m["mass"] - n["mass"]) / n["mass"],
        "drop_change": abs(m["drop"] - n["drop"]) / max(abs(n["drop"]), 1e-30),
    }


def passes(m, diff):
    gates = CFG["gates"]
    return (
        min(m["drop"], m["flux_in"], m["flux_out"]) > 0
        and m["flux_imbalance"] < gates["flux_imbalance"]
        and all(value < gates[k] for k, value in diff.items())
    )


def solve(case, out):
    start = time.perf_counter()
    solid = flags(case)
    speed = CFG["solver"]["nu"] * CFG["solver"]["Re_H"] / solid.shape[1]
    np.save(out / "solid.npy", solid)
    sc = setup(solid, speed)
    previous = anchor = None
    anchor_step = 0
    streak = 0
    status = "step_limit"
    window = CFG["window"]
    with (out / "history.jsonl").open("x", encoding="utf8") as log:
        for step in range(0, CFG["max_steps"][case] + 1, window):
            if step:
                sc.run(window)
            rho = np.asarray(sc.density[:, :]).squeeze().copy()
            vel = np.asarray(sc.velocity[:, :]).copy()
            if not np.isfinite(rho[~solid]).all() or not np.isfinite(vel[~solid]).all():
                status = "nonfinite"
                break
            m, p, q = measure(rho, vel, solid, case)
            current = (rho[~solid], vel[~solid], m)
            diff = changes(current, previous) if previous else {}
            ok = bool(previous and passes(m, diff))
            row = dict(
                step=step,
                seconds=time.perf_counter() - start,
                window_pass=ok,
                **m,
                **diff,
            )
            if anchor:
                row["continuation_changes"] = changes(current, anchor)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            tmp = out / "snapshot.tmp.npz"
            np.savez(
                tmp,
                step=step,
                rho=rho,
                velocity=vel,
                pressure=(rho - 1) / 3,
                pressure_x=p,
                mass_flux_x=q,
                solid=solid,
            )
            tmp.replace(out / "snapshot.npz")
            if anchor:
                if not ok:
                    status = "continuation_failed"
                    break
                if step - anchor_step >= CFG["continuation"]:
                    status = (
                        "passed"
                        if passes(m, row["continuation_changes"])
                        else "continuation_failed"
                    )
                    break
            streak = streak + 1 if ok and step >= CFG["min_steps"] else 0
            if anchor is None and streak == CFG["consecutive"]:
                anchor = current
                anchor_step = step
            previous = current
    if (
        case != "B"
        and status == "passed"
        and max(m["profile_error"], m["line_error"], abs(m["drop_ratio"] - 1))
        >= CFG["gates"]["analytic"]
    ):
        status = "analytic_failed"
    save(
        out / "result.json",
        {
            "case": case,
            "status": status,
            "step": step,
            "seconds": time.perf_counter() - start,
            "peak_working_set_bytes": peak_rss(),
            "inlet_speed": speed,
            "last": m,
            "fields_sha256": sha(out / "snapshot.npz"),
            "history_sha256": sha(out / "history.jsonl"),
        },
    )


def launch(out):
    out.mkdir(parents=True, exist_ok=False)
    versions = {p: version(p) for p in CFG["packages"]}
    if versions != CFG["packages"] or platform.python_version() != CFG["python"]:
        raise ValueError("Activate the pinned solver environment")
    ledger = {
        "protocol": CFG["id"],
        "config_sha256": sha(CONFIG),
        "script_sha256": sha(Path(__file__)),
        "commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "packages": versions,
        "cases": {},
    }
    save(out / "run.json", ledger)
    for case in ("A16", "A32", "B"):
        folder = out / case
        folder.mkdir()
        now = time.perf_counter()
        with (folder / "execution.log").open("w") as log:
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, str(folder), "--worker", case],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=CFG["wall_seconds"],
                    env=dict(
                        os.environ,
                        OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1",
                        MKL_NUM_THREADS="1",
                    ),
                )
                result = (
                    json.loads((folder / "result.json").read_bytes())
                    if proc.returncode == 0
                    else {"status": "execution_error", "code": proc.returncode}
                )
            except subprocess.TimeoutExpired:
                result = {"status": "timeout"}
        result["wall_seconds"] = time.perf_counter() - now
        ledger["cases"][case] = result
        save(out / "run.json", ledger)
        print(case, result["status"], flush=True)
        if result["status"] != "passed":
            return False
        if case == "A32":
            difference = abs(
                result["last"]["drop_ratio"]
                - ledger["cases"]["A16"]["last"]["drop_ratio"]
            )
            ledger["normalized_drop_grid_difference"] = difference
            ledger["mesh_pass"] = difference < CFG["gates"]["mesh"]
            save(out / "run.json", ledger)
            if not ledger["mesh_pass"]:
                return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", choices=CFG["cases"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        solve(args.worker, args.output)
    else:
        sys.exit(0 if launch(args.output.resolve()) else 1)
