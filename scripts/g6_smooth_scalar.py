"""Predict Smooth development pressure drop using matched pooled-geometry ridge fits."""

import csv
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
from s4_protocol import SOURCE_TRANSFORM, decode_density, field_observables
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "data/metadata/g6_smooth_scalar.json").read_bytes())


def data(split):
    path = ROOT / f"data/raw/smooth_{split}_2D.h5"
    record = next(
        r
        for r in json.loads((ROOT / "data/metadata/mendeley-v2.json").read_bytes())
        if r["filename"] == path.name
    )
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != record["sha256"]:
            raise ValueError("Unexpected Smooth source")
    x, y, names = [], [], []
    with h5py.File(path) as f:
        for name, fill, target in zip(
            f["name"], f["input/fill"], f["output/p"], strict=True
        ):
            fill = fill[0]
            solid = np.pad(fill.astype(bool), ((0, 0), (1, 1)), constant_values=True)
            sdf = (distance_transform_edt(~solid) - distance_transform_edt(solid))[
                :, 1:-1
            ] / 256
            x.append(
                np.stack([fill, sdf])
                .reshape(2, 20, 16, 16, 16)
                .mean((2, 4))
                .reshape(2, 320)
            )
            rho = decode_density(target[0], f["bounds"][:], SOURCE_TRANSFORM)
            y.append(field_observables(rho, fill)["pressure_drop_lattice"])
            names.append(name.decode())
    return np.asarray(x), np.asarray(y), names


def main():
    start = time.monotonic()
    train, y, _ = data("train")
    dev, target, names = data("validation")
    root = ROOT / "reports/g6_smooth_scalar"
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {"sample": name, "true_drop": float(t)}
        for name, t in zip(names, target, strict=True)
    ]
    result = {
        "protocol": SPEC["id"],
        "train_rows": len(y),
        "dev_rows": len(target),
        "fits": {},
    }
    for name, with_distance in [("fill", False), ("fill_sdf", True)]:
        a, b = train.copy(), dev.copy()
        if not with_distance:
            a[:, 1], b[:, 1] = 0, 0
        a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
        mu, sigma = a.mean(0), a.std(0)
        constant = sigma < 1.0e-12
        sigma[constant] = 1
        aa, bb = (a - mu) / sigma, (b - mu) / sigma
        aa[:, constant], bb[:, constant] = 0, 0
        tick = time.perf_counter()
        ridge = Ridge(
            alpha=SPEC["ridge_alpha_sum_squared_errors"], solver="cholesky"
        ).fit(aa, y)
        fit_seconds = time.perf_counter() - tick
        pred = ridge.predict(bb)
        diff = pred - target
        np.savez_compressed(
            root / (name + ".npz"),
            weight=ridge.coef_,
            bias=ridge.intercept_,
            mean=mu,
            scale=sigma,
            constant=constant,
        )
        for row, v in zip(rows, pred, strict=True):
            row[name] = float(v)
        result["fits"][name] = {
            "fit_seconds": fit_seconds,
            "mae": float(np.mean(abs(diff))),
            "bias": float(np.mean(diff)),
            "p90_abs": float(np.quantile(abs(diff), 0.9)),
            "R2": float(ridge.score(bb, target)),
            "spearman": float(spearmanr(pred, target).statistic),
        }
    with (root / "predictions.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result["worker_seconds"] = time.monotonic() - start
    (root / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
