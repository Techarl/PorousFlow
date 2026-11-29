"""Run the frozen manufactured slit and compare both numerical solvers to the analytical field."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from build_adam import ROOT, SOURCES, sha
sys.path.insert(0, str(ROOT / "scripts"))
from audit_adam_fvm import convergence, numeric_csv, read_deck


CONFIG = ROOT / "data/metadata/matched_slit_v1.json"
CFG = json.loads(CONFIG.read_bytes())
N = CFG["grid"]["n"]
A, B = CFG["grid"]["tap_columns"]
MU = CFG["fluid"]["dynamic_viscosity"]
DP = CFG["fluid"]["left_minus_right_pressure"]
G = DP / CFG["fluid"]["distance_between_boundary_centers"]
LO, HI = CFG["grid"]["solid_rows_half_open"]
SOLID = np.broadcast_to(((np.arange(N) >= LO) & (np.arange(N) < HI))[:, None], (N, N)).copy()
H = N - HI + LO
K = H ** 3 / (12 * N)
FLUID = ~SOLID
E = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)])
OPPOSITE = [0, 3, 4, 1, 2, 7, 8, 5, 6]
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)[:, None, None]


def relative_difference(now, old):
    return float(np.linalg.norm(now - old) / max(np.linalg.norm(old), 1e-30))


def write_json(path, value):
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)

def text_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fields(f):
    rho = f.sum(axis=0)
    ux = np.sum(f * E[:, 0, None, None], axis=0) / rho
    uy = np.sum(f * E[:, 1, None, None], axis=0) / rho
    ux[SOLID] = uy[SOLID] = 0
    return rho, ux, uy


def equilibrium(rho, ux, uy):
    eu = E[:, 0, None, None] * ux + E[:, 1, None, None] * uy
    return W * rho * (1 + 3 * eu + 4.5 * eu ** 2 - 1.5 * (ux ** 2 + uy ** 2))


def pressure_ends(f, rho_left, rho_right):
    # Zou-He on-site reconstruction with zero transverse velocity at pore end nodes.
    # Populations streaming across the x extent are overwritten at each end.
    fluid_rows = FLUID[:, 0]
    for j, rho, forward, back, forward_up, forward_down, back_up, back_down in [
        (0, rho_left, 1, 3, 5, 8, 6, 7), (-1, rho_right, 3, 1, 6, 7, 5, 8)
    ]:
        at = f[:, fluid_rows, j].copy()
        momentum = rho - (at[0] + at[2] + at[4] + 2 * (at[back] + at[back_up] + at[back_down]))
        f[forward, fluid_rows, j] = at[back] + 2 * momentum / 3
        f[forward_up, fluid_rows, j] = at[back_down] + (at[4] - at[2]) / 2 + momentum / 6
        f[forward_down, fluid_rows, j] = at[back_up] + (at[2] - at[4]) / 2 + momentum / 6


def run_lbm(out):
    method = CFG["lbm"]
    rho_left, rho_right = 1 + 1.5 * DP, 1 - 1.5 * DP
    rho = np.tile(np.linspace(rho_left, rho_right, N), (N, 1))
    f = equilibrium(rho, np.zeros_like(rho), np.zeros_like(rho))
    neighbors = [np.roll(SOLID, (dy, dx), axis=(0, 1)) for dx, dy in E]
    old = None
    streak = 0
    history = []
    for step in range(1, method["max_steps"] + 1):
        rho, ux, uy = fields(f)
        diff = f - equilibrium(rho, ux, uy)
        reverse = diff[OPPOSITE]
        post = f - 0.5 * (method["omega_even"] * (diff + reverse) + method["omega_odd"] * (diff - reverse))
        for i, (dx, dy) in enumerate(E):
            f[i] = np.where(neighbors[i], post[OPPOSITE[i]], np.roll(post[i], (dy, dx), axis=(0, 1)))
        # Solid populations are unused by the pull/bounce scheme. Keep their moments finite.
        f[:, SOLID] = W[:, 0, 0, None]
        pressure_ends(f, rho_left, rho_right)
        if step % method["monitor_interval"]:
            continue
        rho, ux, uy = fields(f)
        p = (rho - 1) / 3
        velocity = np.stack([ux[FLUID], uy[FLUID]])
        if not np.isfinite(velocity).all() or not np.isfinite(p[FLUID]).all():
            raise ValueError(f"Nonfinite LBM field at iteration {step}")
        if old is not None:
            change_u = relative_difference(velocity, old[0])
            change_p = relative_difference(p[FLUID], old[1])
            history.append([step, change_u, change_p])
            if change_u < method["relative_velocity_change"] and change_p < method["relative_pressure_change"]:
                streak += 1
            else:
                streak = 0
        if streak == method["steady_checks"]:
            break
        old = velocity.copy(), p[FLUID].copy()
    np.savez_compressed(out / "fields.npz", p=p, u=ux, v=uy, rho=rho)
    np.savetxt(out / "history.csv", history, delimiter=",", header="step,relative_u_change,relative_p_change", comments="")
    return {"iterations": step, "steady_streak": streak, "native_stop": "steady" if streak == method["steady_checks"] else "cap",
            "peak_mach": float(np.hypot(ux, uy)[FLUID].max() * 3 ** 0.5)}


def run_fvm(out, build):
    executable = build / "adam_control.exe"
    details = json.loads((build / "build.json").read_bytes())
    if details["source_sha256"] != SOURCES or sha(executable) != details["executable_sha256"]:
        raise ValueError("FVM build hash mismatch")
    (out / "build.json").write_bytes((build / "build.json").read_bytes())
    (out / "00000.jpg").write_bytes(f"P5\n{N} {N}\n255\n".encode() + (SOLID.astype("u1") * 255).tobytes())
    fvm = CFG["fvm"]
    inputs = dict(DomainHeight=N, DomainWidth=N, Dens=1, Visc=MU, MeshAmp=1, InputName="00000.jpg",
                  PL=DP, PR=0, RelaxFactor=fvm["relax"], OutputName="batch.csv", printMaps=1,
                  MaxIterGlobal=fvm["max_global"], ResidualConv=fvm["residual"],
                  MaxIterSolver=fvm["max_pressure"], SolverConv=fvm["pressure_convergence"],
                  nCores=1, nImg=1, Verbose=0)
    (out / "input.txt").write_text("\n".join(f"{k}: {v}" for k, v in inputs.items()) + "\n", encoding="ascii")
    with (out / "solver.log").open("w") as log:
        subprocess.run([executable.resolve()], cwd=out, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=fvm["wall_time_cap_s"])
    if "failed" in (out / "solver.log").read_text().lower():
        raise ValueError("CUDA error in author solver log")
    with (out / "state.bin").open("rb") as source:
        def take(dtype, shape):
            return np.fromfile(source, dtype=dtype, count=np.prod(shape)).reshape(shape)
        flags = take("<u4", (N, N))
        p = take("<f4", (N, N)).astype("f8")
        uf = take("<f4", (N, N + 1)).astype("f8")
        vf = take("<f4", (N + 1, N)).astype("f8")
        assert not source.read(1)
    if not np.array_equal(flags, SOLID.astype("u4")):
        raise ValueError("Effective FVM grid differs from preregistered raster")
    ux = 0.5 * (uf[:, :-1] + uf[:, 1:])
    uy = 0.5 * (vf[:-1] + vf[1:])
    np.savez_compressed(out / "fields.npz", p=p, u=ux, v=uy, rho=np.ones_like(p), u_face=uf, v_face=vf)
    with (out / "batch.csv").open() as stream:
        row, = csv.DictReader(stream)
    it, residual = int(row["iter"]), float(row["RMS"])
    return {"iterations": it, "publisher_max_cell_residual": residual,
            "native_K_column": float(row["K"]), "native_wall_s": float(row["time"]),
            "build": details, "input_sha256": sha(out / "input.txt")}


def metrics(folder, kind):
    gates = CFG["gates"]
    with np.load(folder / "fields.npz") as data:
        p, u, v, rho = (data[key] for key in ["p", "u", "v", "rho"])
        if not np.isfinite(np.stack([p, u, v, rho])[:, FLUID]).all():
            raise ValueError("Nonfinite native field")
        q = (np.where(FLUID, u, 0) * rho).sum(axis=0)
        pore_flux = np.where(FLUID, u, 0).sum(axis=0)
        pressure = p[FLUID[:, 0]].mean(axis=0)
        dp = float(pressure[A] - pressure[B])
        ub = float(pore_flux[A:B+1].mean() / N)
        if dp == 0:
            raise ValueError("Zero measured tap difference")
        measured_k = MU * ub * (B - A) / dp
        positions = (np.arange(N) - HI) % N + 0.5
        analytic = G * positions * (H - positions) / (2 * MU)
        sample = FLUID[:, 0]
        u_error = relative_difference(u[sample, N // 2], analytic[sample])
        center_mass_spread = float(np.ptp(q) / abs(q.mean()))
        values = {"positive_drop_and_flux": bool(min(dp, q.min()) > 0),
                  "center_section_mass_spread": center_mass_spread, "delta_p": dp, "U_superficial_interior": ub,
                  "tap_error": abs(dp / (G * (B - A)) - 1),
                  "K": measured_k, "K_over_Hdomain_squared": measured_k / N ** 2, "K_error": abs(measured_k / K - 1),
                  "profile_error": u_error, "boundary_drop": float(pressure[0] - pressure[-1]),
                  "max_solid_ux_abs": float(np.abs(u[SOLID]).max()),
                  "interior_mass_spread": float(np.ptp(q[A:B+1]) / abs(q[A:B+1].mean()))}
        mass_spread = center_mass_spread
        checks = {}
        if kind == "fvm":
            uf, vf = data["u_face"], data["v_face"]
            face_flux = uf.sum(axis=0)
            mass_spread = float(np.ptp(face_flux) / abs(face_flux.mean()))
            normalized = float(np.abs((-np.diff(uf, axis=1) + np.diff(vf, axis=0))[:, 1:-1]).max() / abs(ub * N / H))
            # This signed combination matches the native orientation and ResidualContinuity().
            values.update(face_section_mass_spread=mass_spread, normalized_local_residual=normalized,
                          face_flux_in=float(face_flux[0]), face_flux_out=float(face_flux[-1]),
                          face_flux_interior_mean=float(face_flux[1:-1].mean()),
                          native_K_reconstructed=float(face_flux.mean() * MU / (DP * N ** 2)))
            checks["native_interior_local_mass"] = normalized < gates["native_fvm_interior_cell_residual_over_mean_pore_mass_flux_max"]
            values["positive_drop_and_flux"] &= bool(face_flux.min() > 0)
        checks.update(positive=values["positive_drop_and_flux"], conservation=mass_spread < gates["all_section_mass_flux_range_over_mean_max"],
                      pressure=values["tap_error"] < gates["interior_pressure_drop_relative_error_max"],
                      permeability=values["K_error"] < gates["interior_K_relative_error_max"],
                      velocity_profile=u_error < gates["midplane_velocity_profile_relative_L2_max"])
    return values, checks


def audit_stop(folder, kind, result):
    if kind == "fvm":
        with (folder / "batch.csv").open() as stream:
            summary, = csv.DictReader(stream)
        trace = numeric_csv(folder / "ConvData_00000.csv", "iter,K,R,Kchange")
        audit = convergence(trace, summary, read_deck(folder / "input.txt"))
        if not audit["all_active_values_finite"]:
            raise ValueError("Nonfinite FVM history")
        result["termination_audit"] = audit
        result["native_stop"] = audit["termination_evidence"]
        return result["native_stop"] in ("permeability_plateau_inferred_from_loop", "residual_threshold")
    trace = numeric_csv(folder / "history.csv", "step,relative_u_change,relative_p_change")
    method = CFG["lbm"]
    steps = np.arange(method["monitor_interval"] * 2, result["iterations"] + 1, method["monitor_interval"])
    if not (np.isfinite(trace).all() and np.array_equal(trace[:, 0], steps)):
        raise ValueError("LBM monitoring trace is incomplete or nonfinite")
    steady = trace[-method["steady_checks"]:, 1:]
    tolerances = np.array([method["relative_velocity_change"], method["relative_pressure_change"]])
    return len(steady) == method["steady_checks"] and bool(np.all(steady < tolerances)) and result["native_stop"] == "steady"


def wall_diagnostic(folder, value):
    # Independent stencil prediction when tangential u is zero at the first solid centers.
    # Order fluid samples from the upper edge of the solid band across the periodic seam.
    rows = (np.arange(H) + HI) % N
    i = np.arange(1, H + 1)
    local_g = value["delta_p"] / (B - A)
    midlink = local_g * (i - .5) * (H - i + .5) / (2 * MU)
    node_wall = local_g * i * (H + 1 - i) / (2 * MU)
    node_k = H * (H + 1) * (H + 2) / (12 * N)
    with np.load(folder / "fields.npz") as data:
        ux = data["u"][rows, N // 2]
        return {"role": "secondary, source-derived wall-location diagnostic; frozen gates unchanged",
                "K_if_tangential_zero_at_first_solid_centers": node_k,
                "K_relative_difference_vs_node_wall": value["K"] / node_k - 1,
                "midplane_u_L2_at_measured_gradient_vs_midlink": relative_difference(ux, midlink),
                "midplane_u_L2_at_measured_gradient_vs_node_wall": relative_difference(ux, node_wall)}


def compare(out):
    results = {}
    for kind in ("fvm", "lbm"):
        folder = out / kind
        result = {}
        try:
            result = json.loads((folder / "run.json").read_bytes())
            if result["protocol_sha256"] != text_sha(CONFIG):
                raise ValueError("Protocol changed")
            for name, digest in result["files_sha256"].items():
                if sha(folder / name) != digest:
                    raise ValueError(f"Run artifact hash mismatch for {name}")
            if kind == "fvm" and "build.json" in result["files_sha256"]:
                result["build"] = json.loads((folder / "build.json").read_bytes())
            if not result["ok"]:
                raise ValueError(result.get("error", "Run failed"))
            stopped = audit_stop(folder, kind, result)
            result["metrics"], result["checks"] = metrics(folder, kind)
            result["checks"]["native_stop"] = stopped
            result["wall_location_diagnostic"] = wall_diagnostic(folder, result["metrics"])
        except (OSError, ValueError, KeyError, RuntimeError, IndexError) as exc:
            result["checks"] = {"verified_run": False}
            result["verification_failure"] = str(exc)
        results[kind] = result
    difference = None
    if all("metrics" in r for r in results.values()):
        difference = abs(results["fvm"]["metrics"]["K"] - results["lbm"]["metrics"]["K"]) / K
    compatible = difference is not None and difference < CFG["gates"]["between_solver_K_relative_to_analytic_max"]
    return {"protocol_sha256": text_sha(CONFIG), "solid_sha256_yx_u1": hashlib.sha256(SOLID.astype("u1").tobytes()).hexdigest(),
            "comparison_sha256": text_sha(Path(__file__)), "history_audit_sha256": text_sha(ROOT / "scripts/audit_adam_fvm.py"),
            "continuum_K": K, "continuum_K_over_Hdomain_squared": K / N ** 2,
            "cross_K_difference_over_analytic": difference, "cross_K_pass": compatible,
            "bridge_pass": compatible and all(all(r["checks"].values()) for r in results.values()), "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fvm", "lbm", "compare"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        result = compare(args.out)
        write_json(args.out / "result.json", result)
        if not result["bridge_pass"]:
            raise SystemExit(2)
        return
    if args.action == "fvm" and args.build is None:
        parser.error("fvm requires --build")
    out = args.out / args.action
    out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    result = {"ok": False, "protocol_sha256": text_sha(CONFIG), "implementation_sha256": text_sha(Path(__file__)),
              "numpy": np.__version__}
    try:
        stats = run_fvm(out, args.build) if args.action == "fvm" else run_lbm(out)
        result.update(ok=True, **stats)
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result.update(wall_s=time.perf_counter() - t, files_sha256={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
        write_json(out / "run.json", result)


if __name__ == "__main__":
    main()
