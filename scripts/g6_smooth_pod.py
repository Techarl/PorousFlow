"""Train-only complete-grid and observed-fluid pressure decompositions on Smooth v2."""

import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
from s4_protocol import REGIONS, SOURCE_TRANSFORM, decode_density
from scipy.ndimage import label
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 4
RANKS = (1, 2, 4, 8)


def pooled(a):
    return a.reshape(320 // BLOCK, BLOCK, 256 // BLOCK, BLOCK).sum((1, 3)).ravel()


def read_split(split):
    records = json.loads((ROOT / "data/metadata/mendeley-v2.json").read_bytes())
    name = f"smooth_{split}_2D.h5"
    path = ROOT / "data/raw" / name
    digest = next(r["sha256"] for r in records if r["filename"] == name)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(name)
    out = {
        key: [] for key in ("whole", "fluid", "detrended", "weight", "profile", "drop")
    }
    skipped, excluded = [], []
    lo, hi = (slice(*b) for b in REGIONS["domain"])
    with h5py.File(path) as f:
        bounds = f["bounds"][:]
        for i in range(len(f["name"])):
            fill = f["input/fill"][i, 0]
            if not np.isin(fill, [0, 1]).all():
                raise ValueError("The released Smooth binary mask changed")
            comp, _ = label(fill == 0, structure=np.ones((3, 3), dtype=np.int8))
            ids = (set(comp[0]) & set(comp[-1])) - {0}
            if not ids:
                skipped.append(i)
                continue
            fluid = np.isin(comp, list(ids))
            excluded.append(int(np.count_nonzero((fill == 0) & ~fluid)))
            pressure = (
                decode_density(f["output/p"][i, 0], bounds, SOURCE_TRANSFORM) - 1
            ) / 3
            pressure -= pressure[hi][fluid[hi]].mean()
            drop = pressure[lo][fluid[lo]].mean()
            xs = np.arange(320)[:, None] + 0.5
            x_centers = [
                np.average(xs[s, 0], weights=fluid[s].sum(1)) for s in (lo, hi)
            ]
            trend = drop * (x_centers[1] - xs) / (x_centers[1] - x_centers[0])
            count = pooled(fluid)
            for key, field in (("fluid", pressure), ("detrended", pressure - trend)):
                out[key].append(pooled(fluid * field) / count.clip(1))
            out["whole"].append(pressure.ravel().astype(np.float32))
            out["profile"].append((fluid * pressure).sum(1) / fluid.sum(1))
            out["weight"].append(count)
            out["drop"].append(drop)
    arrays = {k: np.asarray(v) for k, v in out.items()}
    arrays["meta"] = {
        "rows": len(out["drop"]),
        "sha256": digest,
        "no_through_rows": skipped,
        "excluded_nonspanning_pore_cells": sum(excluded),
    }
    return arrays


def coef_corr(coeff, drop):
    return {
        "abs_pearson": float(abs(np.corrcoef(coeff, drop)[0, 1])),
        "abs_spearman": float(abs(spearmanr(coeff, drop).statistic)),
    }


def complete_pod(train, dev, key):
    x = train[key]
    mean = x.mean(0, dtype=np.float64)
    gram = np.zeros((len(x), len(x)))
    for s in range(0, x.shape[1], 2048):
        centered = x[:, s : s + 2048] - mean[s : s + 2048]
        gram += centered @ centered.T
    eigen, vectors = np.linalg.eigh(gram)
    eigen, vectors = eigen[::-1].clip(0), vectors[:, ::-1]
    k = max(RANKS)
    basis = np.empty((k, x.shape[1]))
    for s in range(0, x.shape[1], 2048):
        basis[:, s : s + 2048] = (
            vectors[:, :k].T @ (x[:, s : s + 2048] - mean[s : s + 2048])
        ) / np.sqrt(eigen[:k, None])
    target = dev[key] - mean
    coeff = target @ basis.T
    return {
        "training_cumulative_energy": {
            n: float(eigen[:n].sum() / eigen.sum()) for n in RANKS
        },
        "dev_true_projection_rmse": {
            n: float(np.sqrt(np.mean((target - coeff[:, :n] @ basis[:n]) ** 2)))
            for n in RANKS
        },
        "mode1_train_drop": coef_corr(vectors[:, 0], train["drop"]),
        "mode1_dev_drop": coef_corr(coeff[:, 0], dev["drop"]),
    }


def fitted_coeff(weight, weighted_centered, modes):
    # Each row is a different observed-cell set, with its own small normal matrix.
    rank = modes.shape[1]
    products = (modes[:, :, None] * modes[:, None, :]).reshape(len(modes), rank * rank)
    gram = (weight @ products).reshape(len(weight), rank, rank)
    diag = np.arange(rank)
    scale = np.trace(gram, axis1=1, axis2=2) / rank
    gram[:, diag, diag] += 1.0e-10 * np.maximum(scale, 1.0e-14)[:, None]
    return np.linalg.solve(gram, (weighted_centered @ modes)[..., None])[..., 0]


def masked_pod(train, dev, key):
    w, v = train["weight"].astype(float), dev["weight"].astype(float)
    mu = (w * train[key]).sum(0) / w.sum(0).clip(1)
    centered, target = train[key] - mu, dev[key] - mu
    wy, vy = w * centered, v * target
    base_energy = float(np.sum(w * centered**2))
    weighted_init = np.sqrt(w) * centered
    gram = weighted_init @ weighted_init.T
    _, u = np.linalg.eigh(gram)
    output = {}
    for rank in RANKS:
        coeff = u[:, -rank:]
        losses = []
        for _ in range(30):
            modes = fitted_coeff(w.T, wy.T, coeff)
            modes, _ = np.linalg.qr(modes, mode="reduced")
            coeff = fitted_coeff(w, wy, modes)
            error = np.sum(w * (centered - coeff @ modes.T) ** 2)
            losses.append(float(error / base_energy))
            if len(losses) > 1 and abs(losses[-1] - losses[-2]) < 1.0e-6:
                break
        oracle = fitted_coeff(v, vy, modes)
        record = {
            "training_explained_observed_variance": 1 - losses[-1],
            "dev_observed_oracle_rmse": float(
                np.sqrt(np.sum(v * (target - oracle @ modes.T) ** 2) / v.sum())
            ),
            "iterations": len(losses),
            "final_two_unexplained_fractions": losses[-2:],
        }
        if rank == 1:
            record["mode1_train_drop"] = coef_corr(coeff[:, 0], train["drop"])
            record["mode1_dev_drop"] = coef_corr(oracle[:, 0], dev["drop"])
        output[rank] = record
    return {
        "centered_energy_per_observed_pixel": base_energy / w.sum(),
        "ranks": output,
    }


def main():
    start = time.perf_counter()
    train, dev = read_split("train"), read_split("validation")
    results = {
        "schema": "g6-smooth-pod-1",
        "block": BLOCK,
        "train": train["meta"],
        "development": dev["meta"],
    }
    for key in ("whole", "profile"):
        results[key] = complete_pod(train, dev, key)
    for key in ("fluid", "detrended"):
        results[key] = masked_pod(train, dev, key)
    results["seconds"] = time.perf_counter() - start
    dest = ROOT / "reports/g6_smooth_pod.json"
    dest.write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print(dest, round(results["seconds"], 2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
