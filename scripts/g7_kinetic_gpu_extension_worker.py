"""Metered H256 parity and assigned higher-grid native kinetic work."""

import argparse
import faulthandler
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import g7_kinetic_gpu_worker as base
import g7_kinetic_nvcc as nvcc
import numpy as np

ROOT = base.ROOT
CPU = ROOT / "artifacts/g7_reference/native_trt"
REGISTER = ROOT / "data/metadata/g7_kinetic_gpu_extension.json"
read = lambda p: json.loads(p.read_bytes())


def compare_histories(cpu, output, n):
    a, b = (
        [json.loads(i) for i in (p / "history.jsonl").read_bytes().splitlines()]
        for p in (cpu, output)
    )
    rows = []
    tol = read(REGISTER)["h256"]["required_error_ratio"]
    for c, g in zip(a, b, strict=True):
        magnitudes = {
            key: base.relative(g[key], c[key])
            for key in ("drop", "port_in", "port_out", "mach", "density_excursion")
        }
        # Very small flux spreads, residuals and temporal differences are diagnostics
        # on their dimensionless scale, bounded using the same numerical tolerance.
        absolute = {
            key: abs(g[key] - c[key])
            for key in (
                "macro_ports_relative",
                "macro_all_relative",
                "link_flux_spread",
            )
        }
        absolute.update(
            {"last_" + k: abs(v - c["changes"][k]) for k, v in g["changes"].items()}
        )
        absolute.update(
            {
                "five_" + k: abs(v - c["confirmation"][k])
                for k, v in (g["confirmation"] or {}).items()
            }
        )
        mass = abs(g["mass"] - c["mass"]) / n
        dg = g["link_ledger"]
        dc = c["link_ledger"]
        balance = max(
            abs(dg[k] - dc[k])
            for k in ("closure_error", "open_exchange", "fluid_mass_change")
        )
        passed = (
            g["step"] == c["step"]
            and g["window_pass"] == c["window_pass"]
            and g["streak"] == c["streak"]
            and dg["link_counts"] == dc["link_counts"]
            and all(v <= tol for v in (*magnitudes.values(), *absolute.values()))
            and mass <= 1e-12
            and balance <= 1e-10
        )
        rows.append(
            {
                "step": g["step"],
                "relative": magnitudes,
                "absolute": absolute,
                "absolute_mass_per_site": mass,
                "max_ledger_absolute": balance,
                "passed": passed,
            }
        )
    return rows


def h256(out):
    spec = read(REGISTER)["h256"]
    native_spec = {**base.P["native"], "H": 256, "cpu_id": spec["id"]}
    cpu = CPU / spec["id"] / "H256"
    with patch.dict(base.P, {"native": native_spec}):
        passed = base.native_check(out)
    comparison = read(out / "comparison.json")
    with np.load(cpu / "fields.npz", allow_pickle=False) as c:
        active = c["active"]
        n = int(active.sum())
        arr = {}
        if (out / "fields.npz").is_file():
            with np.load(out / "fields.npz", allow_pickle=False) as g:
                for key in ("rho", "pressure", "velocity"):
                    lhs, rhs = g[key][active], c[key][active]
                    if key == "rho":
                        lhs, rhs = lhs - 1, rhs - 1
                    arr[key] = base.relative(lhs, rhs)
                arr["all_transported_faces"] = base.relative(
                    g["face_mass_flux"], c["face_mass_flux"]
                )
    rows = compare_histories(cpu, out, n)
    passed = (
        passed
        and bool(arr)
        and all(x <= spec["required_error_ratio"] for x in arr.values())
        and all(r["passed"] for r in rows)
    )
    comparison.update(passed=bool(passed), raw_arrays_relative_l2=arr, per_window=rows)
    base.k.base.save(out / "comparison.json", comparison)
    return passed


def solve_third(out, stage):
    assign = CPU / "third_backend_assignment.json"
    allocation = read(assign)
    h = allocation["selected_H"]
    (entry,) = [
        r
        for r in allocation["assignments"]
        if r["backend"] == "gpu" and stage == f"third-{r['id']}-h{h}"
    ]
    ident = entry["id"]
    if (CPU / ident / f"H{h}").exists():
        raise ValueError("A CPU worker owns this geometry and level")
    j = read(CPU / ident / "H256/job.json")
    j.update(H=h, assigned_backend="gpu", allocation_sha256=base.k.base.sha(assign))
    base.k.base.save(out / "job.json", j)
    started = time.perf_counter()

    def ledger(sc, solid):
        view, _, _ = base.host_snapshot(sc, True)
        sc.observed_pdf_view = view
        with (out / "timing.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    {
                        "step": sc.time_steps_run,
                        "elapsed_s": time.perf_counter() - started,
                    }
                )
                + "\n"
            )
        return base.CPU_LINK(view, solid)

    def face(sc, active, led):
        return base.CPU_FACE(sc.observed_pdf_view, active, led)

    with (
        patch.object(base.k.base, "setup", base.gpu_setup),
        patch.object(base.k, "link_measure", ledger),
        patch.object(base.k, "section_flux", face),
        patch.object(sys, "argv", ["kinetic", str(out / "job.json")]),
    ):
        base.native.main()
    obs = read(out / "worker.json")
    passed = obs["status"] == "passed" and obs["kinetic_status"] == "passed"
    base.k.base.save(
        out / "comparison.json",
        {
            "passed": passed,
            "backend": "gpu",
            "id": ident,
            "H": h,
            "reference_status": obs["status"],
            "kinetic_status": obs["kinetic_status"],
            "allocation_sha256": j["allocation_sha256"],
            "worker_sha256": base.k.base.sha(out / "worker.json"),
        },
    )
    return passed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    meter = Path(os.environ["POROUSFLOW_KINETIC_GPU_METER"]).resolve()
    m = read(meter)
    if (
        meter.parent != (ROOT / "artifacts/g7_models/gpu_jobs").resolve()
        or m["status"] != "running"
        or m["stage"] != "reference-kinetic-gpu-" + args.stage
    ):
        raise ValueError("Matching main GPU meter required")
    faulthandler.enable()
    faulthandler.dump_traceback_later(25, repeat=True)
    import cupy as cp

    if version("cupy-cuda12x") != "13.6.0" or any(
        version(k) != v for k, v in base.k.base.CFG["packages"].items()
    ):
        raise ValueError("Original pinned solver environment required")
    fingerprints = [
        REGISTER,
        Path(__file__),
        Path(base.__file__),
        Path(nvcc.__file__),
        Path(__file__).with_name("g7_kinetic_gpu_extension.py"),
    ]
    base.k.base.save(
        args.out / "environment.json",
        {
            "cupy": cp.__version__,
            "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "cuda_driver": cp.cuda.runtime.driverGetVersion(),
            "gpu_fast_math": False,
            "sources": {
                **base.native.fingerprint(),
                **{p.name: base.k.sha_text(p) for p in fingerprints},
            },
        },
    )
    with nvcc.compiler(cp, args.out):
        passed = (
            h256(args.out)
            if args.stage == "h256"
            else solve_third(args.out, args.stage)
        )
    faulthandler.cancel_dump_traceback_later()
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
