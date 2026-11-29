"""Repeat only the independent v1 obstacle with its frozen v1.1 cap and PDF accounting."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import s5b_run as base

ROOT = base.ROOT
SPEC = ROOT / "data/metadata/independent_lbm_v1_1.json"
CFG = json.loads(SPEC.read_bytes())


def text_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_inputs(*, runtime=True):
    for path, key in (
        (base.CONFIG, "base_config_sha256_lf"),
        (Path(base.__file__), "base_runner_sha256_lf"),
        (ROOT / CFG["prior_ledger"], "prior_ledger_sha256_lf"),
    ):
        if text_sha(path) != CFG[key]:
            raise ValueError(f"Changed frozen input {path}")
    if runtime and (
        platform.python_version() != base.CFG["python"]
        or any(version(p) != v for p, v in base.CFG["packages"].items())
    ):
        raise ValueError("Use the pinned v1 environment")
    prior = json.loads((ROOT / CFG["prior_ledger"]).read_bytes())
    if not prior["mesh_pass"] or any(
        prior["cases"][c]["status"] != "passed" for c in ("A16", "A32")
    ):
        raise ValueError("Prior analytical controls unavailable")
    for c, result in prior["cases"].items():
        folder = ROOT / "reports/s5b_v1" / c
        if base.sha(folder / "snapshot.npz") != result["fields_sha256"]:
            raise ValueError(f"Changed v1 snapshot for {c}")
        original = (
            (folder / "history.jsonl")
            .read_bytes()
            .replace(b"\r\n", b"\n")
            .replace(b"\n", b"\r\n")
        )
        if hashlib.sha256(original).hexdigest() != result["history_sha256"]:
            raise ValueError(f"Changed v1 history for {c}")


def link_measure(sc, solid):
    # The paired CPU pull buffers survive sc.run(even_window): tmp holds the
    # previous post-collision interior and the boundary-written incoming values.
    # src holds the new post-collision interior. Reading either leaves it untouched.
    bd = sc.boundary_handling
    if bd._streaming_pattern != "pull" or len(sc._lbmKernels) != 1 or sc._gpu:
        raise ValueError("Accounting requires the v1 serial pull stream-collide kernel")
    stencil = list(bd.stencil)
    directions = np.asarray(stencil)
    opposite = np.array([stencil.index(tuple(-v for v in d)) for d in stencil])
    blocks = list(sc.data_handling.iterate(ghost_layers=1))
    if len(blocks) != 1:
        raise ValueError("Expected one serial block")
    block = blocks[0]
    before, after = block[sc._tmp_arr_name], block[sc._pdf_arr_name]
    fluid_delta = (after[1:-1, 1:-1][~solid] - before[1:-1, 1:-1][~solid]).sum()
    exchanges = {}
    link_counts = {}
    for boundary, indices in block[
        bd._index_array_name
    ].boundary_object_to_index_list.items():
        if not boundary.inner_or_boundary:
            raise ValueError("Unexpected index-list convention")
        key = type(boundary).__name__
        x, y, direction = (indices[n] for n in ("x", "y", "dir"))
        dx, dy = directions[direction].T
        if solid[x - 1, y - 1].any():
            raise ValueError("Boundary link starts outside the fluid")
        outgoing = before[x, y, direction]
        incoming = before[x + dx, y + dy, opposite[direction]]
        exchanges[key] = float((incoming - outgoing).sum())
        link_counts[key] = len(direction)
    if set(exchanges) != {"UBB", "FixedDensity", "NoSlip"}:
        raise ValueError(f"Missing active boundary links: {exchanges.keys()}")
    return {
        "step": sc.time_steps_run,
        "fluid_mass_change": float(fluid_delta),
        "inward_exchange": exchanges,
        "link_counts": link_counts,
        "open_exchange": exchanges["UBB"] + exchanges["FixedDensity"],
        "closure_error": float(fluid_delta - sum(exchanges.values())),
    }


def worker(out):
    check_inputs()
    setup_v1 = base.setup
    original_cap = base.CFG["max_steps"]["B"]
    with (out / "boundary_links.jsonl").open("x", encoding="utf-8") as log:

        def setup(solid, speed):
            sc = setup_v1(solid, speed)
            run_v1 = sc.run

            def advance(window):
                run_v1(window)
                log.write(json.dumps(link_measure(sc, solid), allow_nan=False) + "\n")
                log.flush()
                if sc.time_steps_run == original_cap:
                    # Independent v1 wrote full arrays at its step limit. Compare
                    # fluid fields only; population values inside rocks have no meaning.
                    with np.load(ROOT / "reports/s5b_v1/B/snapshot.npz") as old:
                        if int(old["step"]) != sc.time_steps_run or not np.array_equal(
                            old["solid"], solid
                        ):
                            raise ValueError("Mismatched v1 snapshot identity")
                        rho = np.asarray(sc.density[:, :]).squeeze()
                        vel = np.asarray(sc.velocity[:, :])
                        base.save(
                            out / "overlap_fields.json",
                            {
                                "step": sc.time_steps_run,
                                "matched_solid": True,
                                "max_abs_fluid_density": float(
                                    np.abs(rho[~solid] - old["rho"][~solid]).max()
                                ),
                                "max_abs_fluid_velocity": float(
                                    np.abs(vel[~solid] - old["velocity"][~solid]).max()
                                ),
                            },
                        )

            sc.run = advance
            return sc

        # Keep the original worker loop including every gate and continuation decision.
        with (
            patch.object(base, "setup", setup),
            patch.dict(base.CFG["max_steps"], B=CFG["max_steps"]),
        ):
            base.solve("B", out)


def launch(out):
    check_inputs()
    out.mkdir(exist_ok=False, parents=True)
    started = time.monotonic()
    with (out / "execution.log").open("x", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                [sys.executable, __file__, str(out), "--worker"],
                stdout=log,
                check=False,
                stderr=subprocess.STDOUT,
                timeout=CFG["wall_seconds"],
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
            )
            result = (
                json.loads((out / "result.json").read_bytes())
                if proc.returncode == 0
                else {"status": "execution_error", "returncode": proc.returncode}
            )
        except subprocess.TimeoutExpired:
            result = {"status": "timeout"}
    result.update(
        protocol=CFG["id"],
        wall_seconds=time.monotonic() - started,
        spec_sha256_lf=text_sha(SPEC),
        script_sha256_lf=text_sha(Path(__file__)),
        cpu_workers=1,
        gpu_workers=0,
        git_head=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    if (out / "boundary_links.jsonl").exists():
        result["links_sha256"] = base.sha(out / "boundary_links.jsonl")
    result["text_sha256_lf"] = {
        name: text_sha(out / name)
        for name in ("history.jsonl", "boundary_links.jsonl", "overlap_fields.json")
        if (out / name).exists()
    }
    base.save(out / "run.json", result)
    print(json.dumps(result, indent=2))
    return result["status"] == "passed"


def verify(out):
    check_inputs(runtime=False)
    run = json.loads((out / "run.json").read_bytes())
    for file, key in (
        ("snapshot.npz", "fields_sha256"),
        ("history.jsonl", "history_sha256"),
        ("boundary_links.jsonl", "links_sha256"),
    ):
        if base.sha(out / file) != run[key] and (
            file not in run["text_sha256_lf"]
            or text_sha(out / file) != run["text_sha256_lf"][file]
        ):
            raise ValueError(f"Changed output: {file}")
    for file, checksum in run["text_sha256_lf"].items():
        if text_sha(out / file) != checksum:
            raise ValueError(f"Changed text evidence: {file}")

    def rows(path):
        return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]

    history = rows(out / "history.jsonl")
    links = rows(out / "boundary_links.jsonl")
    old = rows(ROOT / "reports/s5b_v1/B/history.jsonl")
    if [r["step"] for r in history] != list(
        range(0, run["step"] + 1, base.CFG["window"])
    ):
        raise ValueError("Incomplete history")
    if [r["step"] for r in links] != [r["step"] for r in history[1:]]:
        raise ValueError("Missing link observations")
    overlap = list(zip(old, history))
    matched = sum(
        {k: v for k, v in a.items() if k != "seconds"}
        == {k: v for k, v in b.items() if k != "seconds"}
        for a, b in overlap
    )
    with np.load(out / "snapshot.npz") as snap:
        solid = snap["solid"]
        if (
            hashlib.sha256(solid.astype("u1").tobytes()).hexdigest()
            != base.CFG["obstacle"]["native_flag_sha256"]
        ):
            raise ValueError("Snapshot flags differ from the frozen native geometry")
        m, p, q = base.measure(snap["rho"], snap["velocity"], solid, "B")
        if m != run["last"] or int(snap["step"]) != run["step"]:
            raise ValueError("Snapshot and run disagree")
        np.testing.assert_array_equal(p, snap["pressure_x"])
        np.testing.assert_array_equal(q, snap["mass_flux_x"])
        np.testing.assert_array_equal((snap["rho"] - 1) / 3, snap["pressure"])
    first_ok = next((r["step"] for r in history if r["window_pass"]), None)
    continuation = [r for r in history if "continuation_changes" in r]
    result = {
        "status": run["status"],
        "last_step": run["step"],
        "shared_observations": len(overlap),
        "identical_shared_nontiming_rows": matched,
        "first_passing_window": first_ok,
        "passing_windows": sum(r["window_pass"] for r in history),
        "continuation_start": continuation[0]["step"] - base.CFG["window"]
        if continuation
        else None,
        "last_observation": history[-1],
        "final_link_observation": links[-1],
        "max_abs_link_closure_error": max(abs(r["closure_error"]) for r in links),
        "max_abs_wall_exchange": max(
            abs(r["inward_exchange"]["NoSlip"]) for r in links
        ),
        "measured_steps": len(links),
        "consistent_link_counts": all(
            r["link_counts"] == links[0]["link_counts"] for r in links
        ),
    }
    base.save(out / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Fresh evidence directory")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Verify the retained run without invoking a solver",
    )
    args = cli.parse_args()
    if args.worker:
        worker(args.output)
    elif args.verify:
        verify(args.output)
    else:
        sys.exit(0 if launch(args.output.resolve()) else 1)
