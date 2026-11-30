"""CPU replay of all nine frozen regressors on the same 675 internal Task B JPEGs."""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from dual_b_models import NAMES, extract_geometry
from dual_b_pixels import load_corrections
from final_b_compare import (
    BASE,
    CORRECTIONS,
    CPU,
    FEATURES,
    GPU,
    MANIFEST,
    MODELS,
    NEURAL,
    REPORT,
    ROOT,
    input_files,
)
from threadpoolctl import threadpool_limits


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--torch-python",
        default=sys.executable,
        help="Python in the archived training environment with torchvision",
    )
    args = cli.parse_args()
    input_files()
    audit = pd.read_csv(MANIFEST, sep="\t")
    split = pd.read_csv(FEATURES)
    selected = split.loc[split.split.eq("internal"), "sample_id"].to_numpy()
    rows = audit.set_index("sample_id").loc[selected].reset_index()
    if (
        len(rows) != 675
        or not rows.tier.eq(2).all()
        or not rows.role.eq("synthetic").all()
    ):
        raise ValueError("Wrong internal cohort")
    masks = load_corrections(CORRECTIONS)
    start = perf_counter()
    inputs = [extract_geometry(row, masks) for row in rows.itertuples()]
    features = pd.DataFrame([x for x, _ in inputs], index=selected)
    images = np.ascontiguousarray(np.stack([x for _, x in inputs]))
    original = split.set_index("sample_id").loc[selected]
    if not original.d4.eq(features.d4).all():
        raise ValueError("Geometry identity check failed")
    np.testing.assert_allclose(features[NAMES], original[NAMES], rtol=1e-12, atol=1e-15)
    prep_time = perf_counter() - start
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        np.save(folder / "images.npy", images, allow_pickle=False)
        subprocess.run(
            [args.torch_python, str(ROOT / "scripts/final_b_neural_worker.py"), temp],
            check=True,
        )
        versions = json.loads((folder / "metadata.json").read_bytes())
        nn_pred = {
            name: np.load(folder / f"{name}.npy", allow_pickle=False) for name in NEURAL
        }
    train_ids = split.loc[split.split.eq("train") & split.tier.eq(2), "sample_id"]
    k_train = audit.set_index("sample_id").loc[train_ids, "published_k"]
    experiment = "published_sensitivity_group_holdout_"
    replay = []
    summary = []
    for name, target in [(m, t) for t in ["raw", "log"] for m in MODELS] + [
        (m, "raw") for m in NEURAL
    ]:
        start = perf_counter()
        if name in NEURAL:
            path = GPU / name / "best.pt"
            pred, ck = nn_pred[name], versions[name]
            np.testing.assert_allclose(
                [k_train.mean(), k_train.std(ddof=0)],
                [ck["mean"], ck["scale"]],
                rtol=1e-12,
                atol=0,
            )
            receipt = json.loads(next((GPU / name).glob("receipt_*.json")).read_bytes())
            (expected_hash,) = [
                v["sha256"]
                for k, v in receipt["products"].items()
                if Path(k.replace("\\", "/")).name == "best.pt"
            ]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise ValueError("Checkpoint differs from scheduler receipt")
            old = pd.read_csv(GPU / name / "scored.csv", float_precision="round_trip")
            archive = (
                old[old.split.eq("internal")]
                .set_index("sample_id")
                .loc[selected, "predicted_k"]
                .to_numpy()
            )
            # Same tolerance used by the original nine-row GPU-to-CPU controls.
            atol, rtol = ck["scale"] * 1e-3, 0
        else:
            folder = CPU if target == "raw" else CPU / "log_target"
            path = folder / "fits" / f"{experiment}{name}_{target}.joblib"
            fit = joblib.load(path)
            cols = NAMES[:1] if name == "porosity_ridge" else NAMES
            pred = (
                fit.predict(features[cols], num_threads=1)
                if name == "lightgbm"
                else fit.predict(features[cols])
            )
            if target == "log":
                pred = np.exp(pred)
            old = pd.read_csv(
                folder / "predictions.csv.gz", float_precision="round_trip"
            )
            archive = (
                old[
                    old.model.eq(name)
                    & old.experiment.eq("group_holdout")
                    & old.split.eq("internal")
                ]
                .set_index("sample_id")
                .loc[selected, "predicted_k"]
                .to_numpy()
            )
            atol, rtol = 1e-14, 1e-9
        relpath = path.relative_to(ROOT).as_posix()
        subprocess.run(
            ["git", "diff", "--quiet", BASE, "--", relpath], check=True, cwd=ROOT
        )
        diff = np.abs(pred - archive)
        ok = diff <= atol + np.abs(archive) * rtol
        y = rows.published_k.to_numpy()
        oldape = np.abs(y - archive) / y * 100
        newape = np.abs(y - pred) / y * 100
        label = f"{name}_{target}"
        summary.append(
            {
                "model": label,
                "n": len(y),
                "within_tolerance": int(ok.sum()),
                "outside_tolerance": int((~ok).sum()),
                "max_abs_difference": diff.max(),
                "median_abs_difference": np.median(diff),
                "p99_abs_difference": np.quantile(diff, 0.99),
                "worst_sample_id": selected[np.argmax(diff)],
                "mean_abs_difference": diff.mean(),
                "runtime_seconds": (
                    perf_counter()
                    - start
                    + (ck["inference_s"] if name in NEURAL else 0)
                ),
                "absolute_tolerance": atol,
                "relative_tolerance": rtol,
                "original_mape_pct": oldape.mean(),
                "replay_mape_pct": newape.mean(),
                "delta_mape_pp": newape.mean() - oldape.mean(),
                "original_mae": np.abs(y - archive).mean(),
                "replay_mae": np.abs(y - pred).mean(),
                "original_nonpositive": int((archive <= 0).sum()),
                "replay_nonpositive": int((pred <= 0).sum()),
                "artifact": relpath,
                "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        replay.append(
            pd.DataFrame(
                {
                    "model": label,
                    "sample_id": selected,
                    "archive": archive,
                    "cpu": pred,
                    "abs_difference": diff,
                    "within_tolerance": ok,
                }
            )
        )
        print(label, len(y), int(ok.sum()), diff.max(), flush=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    pd.concat(replay, ignore_index=True).to_csv(
        REPORT / "internal_checkpoint_replay_rows.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(summary).to_csv(REPORT / "internal_checkpoint_replay.csv", index=False)
    (REPORT / "internal_checkpoint_replay.json").write_text(
        json.dumps(
            {
                "base": BASE,
                "device": "cpu",
                "threads": 1,
                "torch_version": versions["torch"],
                "torchvision_version": versions["torchvision"],
                "batch_size": 16,
                "geometry_feature_extraction_s": prep_time,
                "instances": 9 * 675,
                "within_tolerance": sum(x["within_tolerance"] for x in summary),
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
