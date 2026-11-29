"""Restore and replay the released native study through its public CPU-only entry points."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def call(name, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / (name + ".py")), *map(str, args)]
    print(" ".join([name, *map(str, args)]), flush=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def restore():
    call("g6_artifacts", "restore", "geometry")
    call("g7_geometry_bundle", "restore")
    for script in ("g7_geometry", "g7_extend_geometry", "g7_expansion"):
        call(script)
    call("g7_split", "--activate", 97, 27, 21, 18, 14, "--challenge", 8)
    call("g7_expansion", "--activate", 24)
    call("g7_reference_bundle", "restore")
    call("g7_reference_bundle", "restore", "--extension-stage", "024")
    call("g7_reference_bundle", "restore", "--mesh")
    call("g7_reference_bundle", "restore", "--refined")
    call("g7_reference_bundle", "restore", "--refined-extension", "024")
    if (ROOT / "data/releases/g7/reference_adaptive.json").is_file():
        call("g7_reference_bundle", "restore", "--adaptive")
    for tag in ("initial", "expanded"):
        call("g7_baseline_bundle", "restore", "--tag", tag)
    call("g7_model_bundle", "restore", "native")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--restore",
        action="store_true",
        help="Restore verified packages and reproduce binary masks",
    )
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Regenerate the primary case tables, sensitivity analyses and figures",
    )
    args = p.parse_args()
    if args.restore:
        restore()
    call("g7_seal_confirmation", "--verify")
    if args.recompute:
        call("g7_interpolation", "evaluate")
        call("g7_study_analysis", "native", "--tag", "expanded")
        call("g7_calibration", "native")
        call("g7_population_coverage", "all")
        call("g7_selective_solve")
        call("g7_hybrid_pressure", "--tag", "expanded", "--recipe", "all")
        call("g7_wall_distance")
        adaptive = (ROOT / "data/releases/g7/reference_adaptive.json").is_file()
        flags = ("--adaptive",) if adaptive else ()
        call("g7_refinement_receipt", "all", "--expanded", *flags)
        suffix = "_adaptive" if adaptive else ""
        refined = f"reports/g7_reference_refined_all_expanded{suffix}.json"
        call(
            "g7_mesh_models",
            "all",
            "--tag",
            "expanded",
            "--refined",
            refined,
        )
        call("g7_mesh_model_report")
        call("g7_report_results", "native")
        call("g7_case_maps")
        call("g7_performance_figure")
    call("g7_verify_metrics")
    print(
        "Native model selection, baseline weights and per-case numerical metrics verified.",
        flush=True,
    )


if __name__ == "__main__":
    main()
