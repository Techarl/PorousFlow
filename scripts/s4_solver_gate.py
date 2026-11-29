"""Replay the pinned upstream solver setup and compare solver and source-geometry controls."""

import argparse
import ast
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import h5py
import imageio.v3 as iio  # noqa: F401 - used by the pinned geometry loader in scope
import numpy as np
from skimage.transform import resize

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT.parent / "upstream"
REV = "96d63f67c333e46840f0c3b4f1bdfff2ab9b9085"
CHECKOUT = "1f5b79e392e5580fb73bb8d3eb6f0ea582fefc5a"
DATA = ROOT / "artifacts/s4_solver"


def upstream_functions(target, mask_mode):
    """Use source setup verbatim except selecting the code generation target and returning the step object."""
    # These symbols form the execution namespace of the pinned upstream function.
    from lbmpy.boundaries import UBB, FixedDensity, NoSlip  # noqa: F401
    from lbmpy.creationfunctions import LBMConfig  # noqa: F401
    from lbmpy.enums import Method, Stencil  # noqa: F401
    from lbmpy.lbstep import LatticeBoltzmannStep  # noqa: F401
    from lbmpy.relaxationrates import relaxation_rate_from_magic_number  # noqa: F401
    from lbmpy.stencils import LBStencil  # noqa: F401
    from pystencils import CreateKernelConfig, Target, make_slice  # noqa: F401

    assert (
        subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
        ).strip()
        == REV
    )
    text = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "show", REV + ":lbmpy/LBM2D.py"], text=True
    )
    defs = {f.name: f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef)}
    setup = ast.get_source_segment(text, defs["simulate_medium"]).split(
        "    sc1.boundary_handling.geometry_to_vtk()"
    )[0]
    if target == "cpu":
        setup = setup.replace(
            "target=Target.GPU, gpu_indexing_params={'block_size': (128, 1)}",
            "target=Target.CPU",
        )
    mask_call = "sc1.boundary_handling.set_boundary_from_mask(wall, mask=mask, ghost_layers=True, inner_ghost_layers=True)"
    if mask_call not in setup:
        raise ValueError("Upstream boundary call changed")
    if mask_mode == "empty":
        setup = setup.replace(
            mask_call, 'assert not mask.any(), "Empty reference only"'
        )
    elif mask_mode == "public-callback":
        # The upstream solver and collision/BC parameters are unchanged. This
        # adapter supplies the identical full-domain Boolean obstacle array to
        # the documented single-block callback instead of the unshipped method.
        setup = setup.replace(
            mask_call,
            "sc1.boundary_handling.set_boundary(wall, mask_callback=lambda *coords: mask, ghost_layers=True, inner_ghost_layers=True)",
        )
    code = (
        ast.get_source_segment(text, defs["load_geometry_from_file"])
        + "\n"
        + setup
        + "    return sc1, wall\n"
    )
    scope = {**globals(), **locals()}
    exec(compile(code, "upstream-LBM2D-probe", "exec"), scope)  # noqa: S102 - source read from the verified Git object
    return scope["load_geometry_from_file"], scope["simulate_medium"]


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def geometry(setup, load):
    path = DATA / "26.png"
    acquired = hashlib.sha1(
        b"blob " + str(path.stat().st_size).encode() + bytes([0]) + path.read_bytes()
    ).hexdigest()
    assert acquired == "9709708708dca615915af5e483180424be5cb107"
    original = load(str(DATA) + os.sep, (638, 510), 26)
    sc, wall = setup(original, (638, 510), "bridge", 64)
    b = sc.boundary_handling
    flag = b.get_flag(wall)
    field = sc.data_handling.gather_array(
        b.flag_interface.flag_field_name, ghost_layers=False
    )
    native = ((field & flag) > 0).astype(np.uint8)
    reduced = resize(native, (320, 256), anti_aliasing=True, preserve_range=True)
    with h5py.File(ROOT / "data/raw/smooth_train_2D.h5", "r") as f:
        expected = f["input/fill"][0, 0]
        name = f["name"].asstr()[0]
    overlap = ((reduced >= 0.5) & (expected >= 0.5)).sum() / (
        (reduced >= 0.5) | (expected >= 0.5)
    ).sum()
    diff = np.abs(expected - reduced).mean()
    # Non-gating ablation: quantify the effect of the resize alone on the fraction of interface cells.
    nearest = resize(
        native, (320, 256), order=0, anti_aliasing=False, preserve_range=True
    )
    return {
        "source": "https://github.com/gengshaoyang/2D-porous-media-images/blob/"
        + CHECKOUT
        + "/porous_media_images/26.png",
        "sha256": sha(path),
        "raw_bytes": path.stat().st_size,
        "shape_native": list(native.shape),
        "source_row": 0,
        "source_name": name,
        "solid_iou": float(overlap),
        "mean_abs_fill": float(diff),
        "fraction_intermediate_replay": float(np.mean((reduced > 0) & (reduced < 1))),
        "fraction_intermediate_release": float(
            np.mean((expected > 0) & (expected < 1))
        ),
        "nearest_vs_aa_mae": float(np.abs(reduced - nearest).mean()),
        "passed": bool(overlap >= 0.99 and diff <= 0.003),
    }


def channel(setup, h):
    L = 8 * h
    sc, _ = setup(np.zeros((h + 2, h + 2)), (L, h), f"channel{h}", 0)
    series = []
    start = time.perf_counter()
    for step in (5000, 10000, 15000, 20000):
        if time.perf_counter() - start >= 1200:
            raise TimeoutError("Channel trial reached its 20-minute wall-clock warning")
        sc.run(5000)
        rho = np.array(sc.density[:, :]).squeeze()
        u = np.array(sc.velocity[:, :])
        a, b = L // 4, 3 * L // 4
        section_flux = (rho * u[:, :, 0]).sum(1)
        drop = (rho[a].mean() - rho[b].mean()) / 3
        eta = (np.arange(h) + 0.5) / h
        measured = u[L // 2, :, 0]
        mean = measured.mean()
        ref = 6 * mean * eta * (1 - eta)
        expected = 12 * (1 / 6) * mean * (b - a) / h**2
        series.append(
            {
                "step": step,
                "drop": float(drop),
                "expected_drop": float(expected),
                "profile_relative_l2": float(
                    np.linalg.norm(measured - ref) / np.linalg.norm(ref)
                ),
                "left_mass_flux": float(section_flux[a]),
                "right_mass_flux": float(section_flux[b]),
                "flux_imbalance": float(
                    abs(section_flux[a] - section_flux[b]) / abs(section_flux[a])
                ),
                "drop_fraction": float(drop / expected),
            }
        )
    f = series[-1]
    change = abs(f["drop"] / series[-2]["drop"] - 1)
    return {
        "height": h,
        "series": series,
        "continuation_fraction": change,
        "passed": bool(
            f["profile_relative_l2"] < 0.05
            and abs(f["drop_fraction"] - 1) < 0.05
            and f["flux_imbalance"] < 0.01
            and change < 0.01
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["geometry", "channel16", "channel32"])
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument(
        "--mask-mode",
        choices=["original", "empty", "public-callback"],
        default="original",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    load, setup = upstream_functions(args.device, args.mask_mode)
    result = (
        geometry(setup, load)
        if args.case == "geometry"
        else channel(setup, int(args.case[7:]))
    )
    result["executable_sha256"] = sha(Path(__file__).resolve())
    result["gate_spec_sha256"] = sha(ROOT / "research/s4_solver_gate_protocol.md")
    result["checkout_at_run"] = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    result["gate_script_git_status"] = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "status",
            "--porcelain",
            "--",
            "scripts/s4_solver_gate.py",
        ],
        text=True,
    ).strip()
    result.update(
        case=args.case,
        mask_mode=args.mask_mode,
        device=args.device,
        upstream=REV,
        seconds=time.perf_counter() - start,
    )
    print(json.dumps(result, indent=2))
    out = DATA / (args.case + "-" + args.device + "-" + str(time.time_ns()) + ".json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
