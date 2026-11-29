"""Run the predeclared fixed-horizon B diagnostic and verify its archived evidence."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import repeat_s5b_obstacle as repeat
import s5b_run as base

ROOT = base.ROOT
SPEC = ROOT / "data/metadata/independent_lbm_B_fixed_horizon.json"
CFG = json.loads(SPEC.read_bytes())
PRIOR = ROOT / "reports/s5b_v1_1"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check_inputs(runtime):
    repeat.check_inputs(runtime=runtime)
    if repeat.text_sha(repeat.SPEC) != CFG["base_protocol_lf_sha256"]:
        raise ValueError("Changed v1.1 protocol")
    prior = json.loads((PRIOR / "run.json").read_bytes())
    if (
        prior["step"] != 230000
        or base.sha(PRIOR / "snapshot.npz") != prior["fields_sha256"]
    ):
        raise ValueError("Unverified comparison fields")
    for name in ("history.jsonl", "boundary_links.jsonl"):
        if repeat.text_sha(PRIOR / name) != prior["text_sha256_lf"][name]:
            raise ValueError(f"Unverified comparison file {name}")


def worker(out):
    check_inputs(True)
    start = time.monotonic()
    solid = base.flags("B")
    speed = base.CFG["solver"]["nu"] * base.CFG["solver"]["Re_H"] / solid.shape[1]
    sc = base.setup(solid, speed)
    window = base.CFG["window"]
    previous = confirmation = overlap_anchor = None
    prior_history = rows(PRIOR / "history.jsonl")
    prior_links = rows(PRIOR / "boundary_links.jsonl")
    same_history = same_links = 0
    status = "complete"
    with (
        (out / "history.jsonl").open("x", encoding="utf8") as history,
        (out / "boundary_links.jsonl").open("x", encoding="utf8") as links,
    ):
        for step in range(0, CFG["max_steps"] + 1, window):
            index = step // window
            if step:
                sc.run(window)
            rho = np.asarray(sc.density[:, :]).squeeze().copy()
            vel = np.asarray(sc.velocity[:, :]).copy()
            if not np.all(np.isfinite(rho[~solid])) or not np.all(
                np.isfinite(vel[~solid])
            ):
                status = "nonfinite"
                break
            if step:
                link = repeat.link_measure(sc, solid)
                links.write(json.dumps(link, allow_nan=False) + "\n")
                links.flush()
                if index <= len(prior_links):
                    same_links += link == prior_links[index - 1]
            m, p, q = base.measure(rho, vel, solid, "B")
            current = rho[~solid], vel[~solid], m
            diff = base.changes(current, previous) if previous else {}
            row = {
                "step": step,
                "window_pass": bool(previous and base.passes(m, diff)),
                **m,
                **diff,
            }
            if index < len(prior_history):
                old = prior_history[index].copy()
                del old["seconds"]
                overlap_row = row.copy()
                if "continuation_changes" in old:
                    overlap_row["continuation_changes"] = base.changes(
                        current, overlap_anchor
                    )
                if step == 225000:
                    overlap_anchor = current
                same_history += old == overlap_row
            if step == CFG["confirmation_anchor"]:
                confirmation = current
            if step in CFG["confirmation_window_ending_steps"]:
                row["fixed_anchor_changes"] = base.changes(current, confirmation)
            row["seconds"] = time.monotonic() - start
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            previous = current
            temp = out / "snapshot.tmp.npz"
            np.savez(
                temp,
                step=step,
                rho=rho,
                velocity=vel,
                pressure=(rho - 1) / 3,
                pressure_x=p,
                mass_flux_x=q,
                solid=solid,
            )
            temp.replace(out / "snapshot.npz")
            if step == CFG["confirmation_anchor"]:
                shutil.copyfile(out / "snapshot.npz", out / "anchor.npz")
            if step == prior_history[-1]["step"]:
                with np.load(PRIOR / "snapshot.npz") as old:
                    base.save(
                        out / "overlap_fields.json",
                        {
                            "step": step,
                            "matched_solid": np.array_equal(old["solid"], solid),
                            "max_abs_fluid_density": float(
                                np.abs(old["rho"][~solid] - rho[~solid]).max()
                            ),
                            "max_abs_fluid_velocity": float(
                                np.abs(old["velocity"][~solid] - vel[~solid]).max()
                            ),
                            "identical_history_rows": same_history,
                            "compared_history_rows": len(prior_history),
                            "identical_link_rows": same_links,
                            "compared_link_rows": len(prior_links),
                        },
                    )
    result = {
        "outcome": status,
        "step": step,
        "worker_seconds": time.monotonic() - start,
        "peak_working_set_bytes": base.peak_rss(),
    }
    if status == "complete":
        result.update(evaluate(out))
    base.save(out / "result.json", result)


def evaluate(out):
    hist = {r["step"]: r for r in rows(out / "history.jsonl")}
    expected = range(0, CFG["max_steps"] + 1, base.CFG["window"])
    if list(hist) != list(expected):
        raise ValueError("Fixed observation schedule incomplete")
    requested = (
        CFG["acceptance_window_ending_steps"] + CFG["confirmation_window_ending_steps"]
    )
    individual = {}
    for step in requested:
        point = hist[step]
        diff = {
            k: point[k]
            for k in ("density_change", "velocity_change", "mass_drift", "drop_change")
        }
        individual[str(step)] = base.passes(point, diff)
        if individual[str(step)] != point["window_pass"]:
            raise ValueError(f"Window gate inconsistency at {step}")
    final = hist[CFG["max_steps"]]
    overall = base.passes(final, final["fixed_anchor_changes"])
    return {
        "gate_status": "passed" if all(individual.values()) and overall else "failed",
        "specified_windows": individual,
        "whole_confirmation_pass": overall,
        "final_observation": final,
        "fixed_anchor_mass": hist[CFG["confirmation_anchor"]]["mass"],
    }


def launch(out):
    check_inputs(True)
    out.mkdir(exist_ok=False, parents=True)
    started = time.monotonic()
    with (out / "execution.log").open("x", encoding="utf8") as log:
        try:
            proc = subprocess.run(
                [sys.executable, __file__, str(out), "--worker"],
                check=False,
                timeout=CFG["wall_seconds"],
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            result = (
                json.loads((out / "result.json").read_bytes())
                if proc.returncode == 0
                else {"outcome": "execution_error", "returncode": proc.returncode}
            )
        except subprocess.TimeoutExpired:
            result = {"outcome": "timeout"}
    result.update(
        protocol=CFG["id"],
        wall_seconds=time.monotonic() - started,
        script_sha256_lf=repeat.text_sha(Path(__file__)),
        spec_sha256_lf=repeat.text_sha(SPEC),
        accounting_script_sha256_lf=repeat.text_sha(Path(repeat.__file__)),
        cpu_workers=1,
        gpu_workers=0,
        git_head=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    result["evidence_sha256"] = {
        n: base.sha(out / n)
        for n in (
            "snapshot.npz",
            "anchor.npz",
            "history.jsonl",
            "boundary_links.jsonl",
            "overlap_fields.json",
        )
        if (out / n).exists()
    }
    result["text_sha256_lf"] = {
        n: repeat.text_sha(out / n)
        for n in result["evidence_sha256"]
        if not n.endswith(".npz")
    }
    base.save(out / "run.json", result)
    print(json.dumps(result, indent=2))
    return result.get("gate_status") == "passed"


def verify(out):
    check_inputs(False)
    run = json.loads((out / "run.json").read_bytes())
    for name, digest in run["evidence_sha256"].items():
        if base.sha(out / name) != digest and (
            name not in run["text_sha256_lf"]
            or repeat.text_sha(out / name) != run["text_sha256_lf"][name]
        ):
            raise ValueError(f"Changed evidence: {name}")
    comparison = evaluate(out)
    if any(run[key] != value for key, value in comparison.items()):
        raise ValueError("Archived gates and recalculated gates differ")
    with np.load(out / "snapshot.npz") as s:
        solid = s["solid"]
        if (
            int(s["step"]) != run["step"]
            or hashlib.sha256(solid.astype("u1").tobytes()).hexdigest()
            != base.CFG["obstacle"]["native_flag_sha256"]
        ):
            raise ValueError("Unexpected field or geometry identity")
        m, p, q = base.measure(s["rho"], s["velocity"], solid, "B")
        np.testing.assert_array_equal(s["pressure_x"], p)
        np.testing.assert_array_equal(s["mass_flux_x"], q)
        np.testing.assert_array_equal(s["pressure"], (s["rho"] - 1) / 3)
        if any(
            comparison["final_observation"][key] != value for key, value in m.items()
        ):
            raise ValueError("Snapshot and history disagree")
        with np.load(out / "anchor.npz") as a:
            np.testing.assert_array_equal(solid, a["solid"])
            if int(a["step"]) != CFG["confirmation_anchor"]:
                raise ValueError("Incorrect fixed reference step")
            am, _, _ = base.measure(a["rho"], a["velocity"], solid, "B")
            observed = base.changes(
                (s["rho"][~solid], s["velocity"][~solid], m),
                (a["rho"][~solid], a["velocity"][~solid], am),
            )
            for key, value in observed.items():
                np.testing.assert_allclose(
                    value,
                    comparison["final_observation"]["fixed_anchor_changes"][key],
                    rtol=1e-12,
                    atol=0,
                )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Verify recorded outputs without solver dependencies",
    )
    args = cli.parse_args()
    if args.worker:
        worker(args.output)
    elif args.verify:
        verify(args.output)
    else:
        sys.exit(0 if launch(args.output.resolve()) else 1)
