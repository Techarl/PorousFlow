"""Compare first-request and warmed CPU model costs against recorded same-case solver jobs."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from g6_models import (
    DOWN,
    LABELS,
    REPORT,
    ROOT,
    SPLIT,
    UP,
    feature_tensor,
    load_predictor,
    sha,
)
from threadpoolctl import threadpool_limits


def predict_one(case, model, scale):
    mask = np.load(ROOT / case["mask_path"], allow_pickle=False)
    solid = np.pad(mask, ((4, 4), (0, 0)), constant_values=False)
    feature = feature_tensor(solid).unsqueeze(0)
    p = (model(feature) * scale).numpy()[0]
    return p, p[UP].mean(dtype="f8") - p[DOWN].mean(dtype="f8")


def measure(output=None):
    sel = json.loads((REPORT / "selection.json").read_bytes())
    member = next(
        m for m in sel["members"] if m["model"] == "fno_fill_base" and m["seed"] == 42
    )
    checkpoint = ROOT / member["checkpoint"]
    if sha(checkpoint) != member["weights_sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    cases = sorted(
        (
            c
            for c in json.loads(SPLIT.read_bytes())["rows"]
            if c["split"] == "dev"
            and json.loads((LABELS / c["sample_id"] / "result.json").read_bytes())[
                "status"
            ]
            == "passed"
        ),
        key=lambda c: c["sample_id"],
    )
    model, scale = load_predictor(checkpoint, "cpu")
    if output is not None:
        field, drop = predict_one(cases[0], model, scale)
        np.savez_compressed(output, pressure=field, drop=drop)
        return
    predict_one(cases[0], model, scale)
    rows = []
    for case in cases:
        times = []
        for _ in range(7):
            tick = time.perf_counter()
            _, drop = predict_one(case, model, scale)
            times.append(time.perf_counter() - tick)
        solver_s = json.loads(
            (LABELS / case["sample_id"] / "resource.json").read_bytes()
        )["process_wall_s"]
        rows.append(
            {
                "id": case["sample_id"],
                "predicted_drop": float(drop),
                "model_median_s": float(np.median(times)),
                "individual_s": times,
                "solver_process_s": solver_s,
            }
        )
    cold = []
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "field.npz"
        for _ in range(3):
            tick = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--first-request-output",
                    str(dest),
                ],
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                check=True,
            )
            cold.append(time.perf_counter() - tick)
            with np.load(dest) as output_case:
                np.testing.assert_allclose(
                    float(output_case["drop"]), rows[0]["predicted_drop"], rtol=1e-6
                )
    report = {
        "model": member["model"],
        "seed": member["seed"],
        "checkpoint_sha256": member["weights_sha256"],
        "cpu_threads": 1,
        "device": "CPU",
        "warm_repeats_per_case": 7,
        "warm_scope": "Preloaded model. Wall time covers load core NPY from disk, buffer construction, both geometry channels, forward, gauge and tap difference. Result retained in memory.",
        "first_request_scope": "New Python process including dependencies, registered checkpoint/geometry lookup and digest check, single-case CPU prediction, compressed field/drop write and process exit. OS file cache may be warm.",
        "solver_scope": "Same-case recorded per-worker wall time, including solver environment startup, domain setup, integration and native scientific outputs. Archived jobs ran up to two single-threaded workers concurrently.",
        "first_request_id": rows[0]["id"],
        "first_request_seconds": cold,
        "first_request_median_seconds": float(np.median(cold)),
        "same_case_solver_seconds": rows[0]["solver_process_s"],
        "dev_median_warm_seconds": float(
            np.median([r["model_median_s"] for r in rows])
        ),
        "dev_median_solver_seconds": float(
            np.median([r["solver_process_s"] for r in rows])
        ),
        "dev_rows": rows,
    }
    out = ROOT / "reports/g6_study/cpu_cost.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(
        report["first_request_id"],
        report["first_request_median_seconds"],
        report["same_case_solver_seconds"],
        report["dev_median_warm_seconds"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first-request-output", type=Path)
    torch.set_num_threads(1)
    with threadpool_limits(1), torch.inference_mode():
        measure(p.parse_args().first_request_output)
