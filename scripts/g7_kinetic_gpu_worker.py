"""Run an operator-metered CPU/CUDA comparison of the fixed-density kinetic reference."""

import argparse
import faulthandler
import inspect
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import g6_reference as k
import g7_kinetic_nvcc as nvcc
import g7_native_trt_worker as native
import numpy as np
from scipy.ndimage import binary_dilation

ROOT = k.ROOT
SPEC = ROOT / "data/metadata/g7_gpu_kinetic_protocol.json"
P = json.loads(SPEC.read_bytes())["stages"]
CPU_SETUP = k.base.setup
CPU_LINK = k.link_measure
CPU_FACE = k.section_flux


def gpu_setup(solid, speed):
    # The independently frozen CPU builder also hashes into the bridge receipt.
    # Reuse it verbatim except for the one explicit backend selection.
    from pystencils.gpu import gpujit

    gpujit.USE_FAST_MATH = False
    source = inspect.getsource(CPU_SETUP)
    if source.count("target=Target.CPU") != 1:
        raise ValueError("Unexpected frozen setup function")
    scope = dict(CPU_SETUP.__globals__)
    exec(  # noqa: S102 -- the input is the versioned local setup function
        compile(
            source.replace("target=Target.CPU", "target=Target.GPU"),
            "<G7 frozen setup, CUDA>",
            "exec",
        ),
        scope,
    )
    result = scope["setup"](solid, speed)
    if (
        not result._gpu
        or len(result._lbmKernels) != 1
        or result.boundary_handling._streaming_pattern != "pull"
    ):
        raise ValueError("Expected one GPU pull kernel")
    return result


def host_snapshot(sc, gpu):
    """Present a real pair of postcollision buffers to the original host-only ledger."""

    bd = sc.boundary_handling
    (block,) = sc.data_handling.iterate(gpu=gpu, ghost_layers=1)
    arrays = {}
    ids = bd._index_array_name
    if gpu:
        import cupy as cp

        cp.cuda.get_current_stream().synchronize()
        for name in (sc._pdf_arr_name, sc._tmp_arr_name):
            device = block[name]
            if not isinstance(device, cp.ndarray) or device.dtype != np.float64:
                raise ValueError("Expected device-resident FP64 populations")
            arrays[name] = cp.asnumpy(device)
        idx = {
            b: cp.asnumpy(v)
            for b, v in block[ids].boundary_object_to_index_list.items()
        }
        (h,) = sc.data_handling.iterate(gpu=False, ghost_layers=1)
        for b, expected in h[ids].boundary_object_to_index_list.items():
            if not np.array_equal(idx[b], expected):
                raise ValueError("Device boundary index list differs from geometry")
        # post_run explicitly downloaded src, then called the same CPU getter.
        host = h[sc._pdf_arr_name][1:-1, 1:-1]
        if not np.array_equal(
            arrays[sc._pdf_arr_name][1:-1, 1:-1], host, equal_nan=True
        ):
            raise ValueError(
                "Host macroscopic readout source differs from current device PDF"
            )
    else:
        arrays = {n: block[n] for n in (sc._pdf_arr_name, sc._tmp_arr_name)}
        idx = block[ids].boundary_object_to_index_list
    arrays[ids] = SimpleNamespace(boundary_object_to_index_list=idx)
    return (
        SimpleNamespace(
            _gpu=False,
            _pdf_arr_name=sc._pdf_arr_name,
            _tmp_arr_name=sc._tmp_arr_name,
            _lbmKernels=sc._lbmKernels,
            time_steps_run=sc.time_steps_run,
            boundary_handling=bd,
            data_handling=SimpleNamespace(iterate=lambda **_: [arrays]),
        ),
        arrays,
        idx,
    )


def near_wall(solid):
    mask = binary_dilation(solid, structure=np.ones((3, 3), bool))
    mask[:, [0, -1]] = True
    return mask & ~solid


def sample(sc, solid, gpu):
    view, arrays, idx = host_snapshot(sc, gpu)
    before, after = (arrays[n] for n in (sc._tmp_arr_name, sc._pdf_arr_name))
    active = ~solid
    led = CPU_LINK(view, solid)
    flux = CPU_FACE(view, active, led)
    rho = np.asarray(sc.density[:, :]).squeeze()
    vel = np.asarray(sc.velocity[:, :])
    fields = {
        "previous": before[1:-1, 1:-1][active],
        "current": after[1:-1, 1:-1][active],
        "near_wall": after[1:-1, 1:-1][near_wall(solid)],
        "rho": rho[active],
        "velocity": vel[active],
        "drop": np.asarray((rho[1:3].mean() - rho[-3:-1].mean()) / 3),
    }
    sums = dict(
        flux=flux,
        mass=np.asarray(rho[active].sum()),
        mass_change=np.asarray(led["fluid_mass_change"]),
        closure=np.asarray(led["closure_error"]),
        **{b: np.asarray(v) for b, v in led["inward_exchange"].items()},
    )
    dirs = np.asarray(list(sc.boundary_handling.stencil))
    names = [tuple(d) for d in dirs]
    opposite = np.array([names.index(tuple(-d)) for d in dirs])
    links = {}
    for b, a in idx.items():
        # Order is not part of the boundary definition. Pair matching lattice links explicitly.
        order = np.lexsort((a["dir"], a["y"], a["x"]))
        x, y, d = [a[key][order] for key in ("x", "y", "dir")]
        dx, dy = dirs[d].T
        name = type(b).__name__
        links[name] = np.stack((x, y, d), axis=1)
        fields[name + "_out"] = before[x, y, d]
        fields[name + "_in"] = before[x + dx, y + dy, opposite[d]]
    return fields, sums, links


def difference(a, b):
    return float(np.max(np.abs(a - b)))


def tiny(out):
    spec = P["tiny"]
    solid = np.zeros(spec["shape"], dtype=bool)
    solid[slice(*spec["solid_x"]), slice(*spec["solid_y"])] = True
    nvcc.note(out, "cpu_setup")
    cpu = CPU_SETUP(solid, spec["U"])
    nvcc.note(out, "gpu_setup")
    gpu = gpu_setup(solid, spec["U"])
    rows = []
    previous = 0
    for step in spec["steps"]:
        for model in (cpu, gpu):
            nvcc.note(out, "advance", device="gpu" if model._gpu else "cpu", step=step)
            model.run(step - previous)
        previous = step
        nvcc.note(out, "read_buffers", step=step)
        cf, cs, ci = sample(cpu, solid, False)
        gf, gs, gi = sample(gpu, solid, True)
        flags = set(ci) == set(gi) and all(np.array_equal(ci[i], gi[i]) for i in ci)
        fields = {i: difference(cf[i], gf[i]) for i in cf}
        sums = {i: difference(cs[i], gs[i]) for i in cs}
        passed = (
            flags
            and all(d <= spec["array_abs_max"] for d in fields.values())
            and all(d <= spec["summed_abs_max"] for d in sums.values())
        )
        rows.append(
            {
                "step": step,
                "link_identity": flags,
                "max_abs": fields,
                "summed_max_abs": sums,
                "passed": passed,
            }
        )
        k.base.save(
            out / "comparison.json",
            {
                "rows": rows,
                "passed": len(rows) == len(spec["steps"])
                and all(r["passed"] for r in rows),
            },
        )
    return all(r["passed"] for r in rows)


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def native_check(out):
    spec = P["native"]
    original = (
        ROOT
        / "artifacts/g7_reference/native_trt"
        / spec["cpu_id"]
        / ("H" + str(spec["H"]))
    )
    read = lambda p: json.loads(p.read_bytes())
    ref = read(original / "result.json")
    if ref["status"] != "passed" or any(
        k.base.sha(original / name) != ref[key]
        for name, key in [
            ("common_fields.npz", "common_fields_sha256"),
            ("fields.npz", "fields_sha256"),
            ("history.jsonl", "history_sha256"),
        ]
    ):
        raise ValueError("The archived eligible CPU case or its files changed")
    if ref["code_and_protocol_sha256_lf"] != native.fingerprint():
        raise ValueError("CPU reference code or protocol changed")
    k.base.save(out / "job.json", read(original / "job.json"))
    started = time.perf_counter()

    def ledger(sc, solid):
        view, _, _ = host_snapshot(sc, True)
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
        return CPU_LINK(view, solid)

    def face(sc, active, led):
        return CPU_FACE(sc.observed_pdf_view, active, led)

    with (
        patch.object(k.base, "setup", gpu_setup),
        patch.object(k, "link_measure", ledger),
        patch.object(k, "section_flux", face),
        patch.object(sys, "argv", ["kinetic", str(out / "job.json")]),
    ):
        native.main()
    obs = read(out / "worker.json")
    ci, gi = (
        [json.loads(line) for line in (d / "history.jsonl").read_bytes().splitlines()]
        for d in (original, out)
    )
    hist = [(r["step"], r["window_pass"], r["streak"]) for r in ci] == [
        (r["step"], r["window_pass"], r["streak"]) for r in gi
    ]
    if not obs.get("fields_sha256"):
        k.base.save(
            out / "comparison.json",
            {
                "passed": False,
                "kinetic_status": obs["kinetic_status"],
                "same_history_gates": hist,
            },
        )
        return False
    with (
        np.load(original / "common_fields.npz") as c,
        np.load(out / "common_fields.npz") as g,
    ):
        mask = c["active"]
        same_flags = np.array_equal(mask, g["active"]) and np.array_equal(
            c["solid"], g["solid"]
        )
        near = near_wall(~mask)
        err = {
            "pressure": relative(g["pressure"][mask], c["pressure"][mask]),
            "near_wall_pressure": relative(g["pressure"][near], c["pressure"][near]),
            "velocity": relative(g["velocity"][mask], c["velocity"][mask]),
            "all_link_flux": relative(g["Q_mass_faces"], c["Q_mass_faces"]),
            "center_flux": relative(g["Q_center"], c["Q_center"]),
        }
    err.update(
        {
            s: relative(obs[s], ref[s])
            for s in ("drop", "Q", "R", "Q_center_downstream_tap")
            if obs.get(s) is not None
        }
    )
    mass = abs(gi[-1]["mass"] - ci[-1]["mass"]) / int(mask.sum())
    passed = (
        obs["status"] == ref["status"] == "passed"
        and hist
        and same_flags
        and mass <= spec["mass_atol_per_active_site"]
        and all(d <= spec["relative_tolerance"] for d in err.values())
    )
    k.base.save(
        out / "comparison.json",
        {
            "passed": bool(passed),
            "cpu_process_wall_s": ref["process_wall_s"],
            "cpu_status": ref["status"],
            "gpu_status": obs["status"],
            "cpu_step": ref["step"],
            "gpu_step": obs["step"],
            "same_history_gates": hist,
            "same_flags": same_flags,
            "relative": err,
            "absolute_mass_difference_per_site": mass,
            "cpu_receipt_sha256": k.base.sha(original / "result.json"),
        },
    )
    return passed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=P)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    expected = os.environ.get("POROUSFLOW_KINETIC_GPU_METER")
    if not expected or not Path(expected).is_file():
        raise ValueError("Start this worker through the registered primary dispatcher")
    meter = json.loads(Path(expected).read_bytes())
    if (
        meter["stage"] != "reference-kinetic-gpu-" + args.stage
        or meter["status"] != "running"
        or Path(expected).parent.resolve()
        != (ROOT / "artifacts/g7_models/gpu_jobs").resolve()
    ):
        raise ValueError("Missing matching active main GPU meter")
    faulthandler.enable()
    faulthandler.dump_traceback_later(25, repeat=True)
    nvcc.note(args.out, "worker_started", stage=args.stage)
    import cupy as cp

    if version("cupy-cuda12x") != "13.6.0" or any(
        version(name) != v for name, v in k.base.CFG["packages"].items()
    ):
        raise ValueError("Solver package version changed")
    k.base.save(
        args.out / "environment.json",
        {
            "cupy": cp.__version__,
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "cuda_driver": cp.cuda.runtime.driverGetVersion(),
            "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "gpu_fast_math": False,
            "sources": native.fingerprint(),
            "diagnostic_worker_sha256_lf": k.sha_text(Path(__file__)),
            "protocol_sha256_lf": k.sha_text(SPEC),
        },
    )
    with nvcc.compiler(cp, args.out):
        passed = tiny(args.out) if args.stage == "tiny" else native_check(args.out)
    faulthandler.cancel_dump_traceback_later()
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
