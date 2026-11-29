"""Native velocity-driven TRT reference; called as one bounded CPU subprocess per geometry."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from importlib.metadata import version

import numpy as np
from scipy.ndimage import label
import s5b_run as base
from repeat_s5b_obstacle import link_measure

ROOT = base.ROOT
PROTOCOL = ROOT / "data/metadata/g6_lbm_protocol.json"
P = json.loads(PROTOCOL.read_bytes())
G = P["gates"]
STAGE = ROOT / "artifacts/g6_reference"


def sha_text(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint():
    return {p.name: sha_text(p) for p in (PROTOCOL, Path(__file__), Path(base.__file__),
                Path(__file__).with_name("repeat_s5b_obstacle.py"))}


def domain(core, scale):
    if core.shape != (32, 32) or not np.isin(core, (0, 1)).all():
        raise ValueError("Expected binary 32x32 x,y solid core")
    four, _ = label(~core.astype(bool))
    through = bool((set(four[0]) & set(four[-1])) - {0})
    solid = np.pad(core.astype(bool), ((4, 4), (0, 0)))
    solid = solid.repeat(scale, 0).repeat(scale, 1)
    groups, _ = label(~solid, np.ones((3, 3), bool))
    active = np.isin(groups, list((set(groups[0]) | set(groups[-1])) - {0}))
    return solid, active, through


def section_flux(sc, active, ledger):
    # The pre-pull populations carry mass from one active cell to the next;
    # halfway obstacle reflections return to the sending cell. No y wrapping.
    bd = sc.boundary_handling
    dirs = list(bd.stencil)
    block, = sc.data_handling.iterate(ghost_layers=1)
    post = block[sc._tmp_arr_name][1:-1, 1:-1]
    n, h = active.shape
    net = np.zeros(n + 1)
    net[0] = ledger["inward_exchange"]["UBB"]
    net[-1] = -ledger["inward_exchange"]["FixedDensity"]
    for dy in (-1, 0, 1):
        start, end = max(0, -dy), min(h, h - dy)
        yy = slice(start, end)
        neighbor = slice(start + dy, end + dy)
        open_links = active[:-1, yy] & active[1:, neighbor]
        to_right = post[:-1, yy, dirs.index((1, dy))]
        to_left = post[1:, neighbor, dirs.index((-1, -dy))]
        net[1:-1] += np.where(open_links, to_right - to_left, 0).sum(axis=1)
    return net


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def changes(a, b):
    return {"p_change":relative(a[0], b[0]), "u_change":relative(a[1], b[1]),
            "mass_change":abs(a[2]-b[2])/max(abs(b[2]),1e-30),
            "drop_change":abs(a[3]-b[3])/max(abs(b[3]),1e-30)}


def stable(d):
    return (d["p_change"] < G["field_relative_change"] and d["u_change"] < G["velocity_relative_change"]
            and d["mass_change"] < G["relative_mass_change"] and d["drop_change"] < G["relative_drop_change"])


def solve(row, scale, drive, out):
    start = time.perf_counter()
    path = ROOT / row["mask_path"]
    if base.sha(path) != row["mask_sha256"]:
        raise ValueError("Frozen input mask SHA mismatch")
    versions = {k: version(k) for k in base.CFG["packages"]}
    if versions != base.CFG["packages"] or platform.python_version() != base.CFG["python"]:
        raise ValueError("Use the pinned solver environment")
    solid, active, through = domain(np.load(path, allow_pickle=False), scale)
    status = "step_limit" if through else "no_face_connected_path"
    speed = P["nominal_speed"] * drive / scale
    step, last = 0, {}
    fields_sha = None
    if through:
        sc = base.setup(~active, speed)
        window = P["window"] * scale**2
        streak = 0
        past = deque(maxlen=P["confirmation_windows"])
        step_limit = P["max_steps"] * scale**2
        tap_a, tap_b = [slice(i * scale, j * scale) for i, j in P["taps_x"]]
        with (out / "history.jsonl").open("x", encoding="utf8") as hist:
            for step in range(0, step_limit + 1, window):
                if step:
                    sc.run(window)
                rho = np.asarray(sc.density[:, :]).squeeze().copy()
                u = np.asarray(sc.velocity[:, :]).copy()
                if not (np.isfinite(rho[active]).all() and np.isfinite(u[active]).all()):
                    status = "nonfinite"
                    break
                p_lu = (rho - 1) / 3
                pressure = np.where(active, p_lu - p_lu[tap_b].mean(), 0)
                drop = float(pressure[tap_a].mean() - pressure[tap_b].mean())
                mass = float(rho[active].sum())
                current = (pressure[active], u[active], mass, drop)
                if step:
                    ledger = link_measure(sc, ~active)
                    flux = section_flux(sc, active, ledger)
                    macro = np.where(active, rho * u[:, :, 0], 0).sum(1)
                    d = changes(current, past[-1])
                    five = changes(current, past[0]) if len(past) == P["confirmation_windows"] else None
                    spread = float(np.ptp(flux)/max(abs(flux[0]), 1e-30))
                    mach = float(np.linalg.norm(u[active],axis=1).max() * np.sqrt(3))
                    density_excursion = float(abs(rho[active] - 1).max())
                    good = (flux.min() > 0 and drop > 0 and spread < G["face_flux_range_over_inlet"] and
                            mach < G["peak_mach"] and density_excursion < G["relative_density_excursion"] and
                            abs(ledger["closure_error"]) < G["link_ledger_absolute_closure"] and stable(d))
                    streak = streak + 1 if good and step >= P["min_steps"] * scale**2 else 0
                    last = dict(step=step, mass=mass, drop=drop, link_flux_spread=spread, port_in=flux[0],
                                port_out=flux[-1], macro_ports_relative=abs(macro[0]-macro[-1])/max(abs(macro[0]),1e-30),
                                macro_all_relative=float(np.ptp(macro)/max(abs(macro[0]),1e-30)),
                                mach=mach, density_excursion=density_excursion, link_ledger=ledger,
                                streak=streak, changes=d, confirmation=five, window_pass=bool(good))
                    hist.write(json.dumps(last, allow_nan=False) + "\n")
                    hist.flush()
                    if streak >= P["confirmation_windows"] + P["consecutive_windows"] and stable(five):
                        status = "passed"
                        break
                past.append(current)
        if step and status != "nonfinite":
            tmp = out / "fields.tmp.npz"
            np.savez_compressed(tmp, solid=solid, active=active, rho=rho, pressure_lattice=p_lu, pressure=pressure,
                                velocity=u, mass_flux_x=macro, face_mass_flux=flux)
            dest = out / "fields.npz"
            tmp.replace(dest)
            fields_sha = base.sha(dest)
    return dict(id=row["id"], status=status, scale=scale, drive_fraction=drive, U=speed, last=last,
                step=step, seconds=time.perf_counter()-start, rss_peak_B=base.peak_rss(),
                mask_sha256=row["mask_sha256"], code_and_protocol_sha256_lf=fingerprint(), packages=versions,
                solid_cells=int(solid.sum()), active_cells=int(active.sum()), sealed_cells=int((~solid & ~active).sum()),
                fields_sha256=fields_sha, history_sha256=base.sha(out/"history.jsonl") if through else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True, type=Path)
    args = cli.parse_args()
    j = json.loads(args.job.read_bytes())
    result = solve(j["row"], j["scale"], j["drive"], args.job.parent)
    base.save(args.job.parent/"worker.json", result)
