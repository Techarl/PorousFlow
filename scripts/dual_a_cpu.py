"""Audit the released Sandstone pressure pairs and fit full-field frozen CPU baselines."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from audit import fingerprint, invariant_hash
from dual_a_near import find_pairs
from s4_protocol import REGIONS, checked_bounds, decode_density, difference
from scipy.cluster.hierarchy import DisjointSet
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("smooth", "rough")
TRANSFORM = "publisher-sqrt-minmax-v1"
KEYS = ("simulation", "id", "exact", "d4_full", "d4_core", "d4_core_threshold")
SEED, RANK, ALPHA = 42, 8, 100.0
METRICS = (
    "fluid_rmse",
    "fluid_relative_l2",
    "drop_abs_error",
    "encoded_rmse",
    "encoded_relative_l2",
    "core_fluid_rmse",
)


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pressure(encoded, bounds):
    return (decode_density(encoded, bounds, TRANSFORM) - 1.0) / 3.0


def field_scores(pred_pressure, encoded_ref, fill, bounds):
    """Compare two collocated fields in lattice gauge pressure with fractional pore weights."""
    ref = pressure(encoded_ref, bounds)
    weights = 1.0 - np.asarray(fill, dtype=np.float64)
    error = pred_pressure - ref
    weighted_sse = weights * error**2
    lo, hi = checked_bounds(bounds, TRANSFORM)
    u = (3 * np.asarray(pred_pressure, dtype=np.float64) + (1.0 - lo)) / (hi - lo)
    encoded = np.sqrt(np.maximum(u, 0))
    encoded_sse = np.sum((encoded - encoded_ref) ** 2)
    true_drop = difference(ref, weights, *REGIONS["domain"])
    pred_drop = difference(pred_pressure, weights, *REGIONS["domain"])
    if true_drop is None or pred_drop is None:
        raise ValueError("Empty domain tap")
    return {
        "fluid_rmse": np.sqrt(weighted_sse.sum() / weights.sum()),
        "fluid_relative_l2": np.sqrt(weighted_sse.sum() / np.sum(weights * ref**2)),
        "drop_abs_error": abs(pred_drop - true_drop),
        "encoded_rmse": np.sqrt(encoded_sse / ref.size),
        "encoded_relative_l2": np.sqrt(
            encoded_sse / np.sum(encoded_ref.astype(float) ** 2)
        ),
        "core_fluid_rmse": np.sqrt(weighted_sse[32:288].sum() / weights[32:288].sum()),
        "true_drop": true_drop,
        "predicted_drop": pred_drop,
        "below_encoding_min_fraction": np.mean(u < 0),
    }


def features(fill, block=1):
    """Area pool only for the projected-geometry ablation; all values stay fractional."""
    core = fill[32:288]
    if block > 1:
        core = core.reshape(256 // block, block, 256 // block, block).mean((1, 3))
    # Coarse solid-volume map and direction-specific concentration / wall variation.
    n = core.shape[0] // 8
    desc = [core.reshape(8, n, 8, n).mean((1, 3)).ravel()]
    for axis in (0, 1):
        fraction = 1 - core.mean(axis)
        variation = np.abs(np.diff(core, axis=axis)).mean(axis) / block
        desc.extend(
            [
                np.quantile(fraction, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]),
                np.quantile(variation, [0.1, 0.5, 0.9]),
                [variation.mean()],
            ]
        )
    return np.concatenate(desc)


def collect(data):
    files = json.loads((ROOT / "data/metadata/mendeley-v2.json").read_bytes())
    entries = [e for e in files if e["filename"].startswith(DOMAINS)]
    if len(entries) != 4:
        raise ValueError("Expected four Sandstone HDF5 files")
    rows, xs, ys, audit = [], {1: [], 4: []}, [], {}
    for entry in entries:
        name = entry["filename"]
        domain, split, _ = name.split("_")
        path = data / name
        with path.open("rb") as f:
            if (
                path.stat().st_size != entry["size"]
                or hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]
            ):
                raise ValueError(f"Publisher file mismatch: {path}")
        with h5py.File(path) as h:
            bounds = h["bounds"][:]
            checked_bounds(bounds, TRANSFORM)
            fill, target = h["input/fill"], h["output/p"]
            if (
                fill.shape != target.shape
                or fill.shape != (len(h["name"]), 1, 320, 256)
                or fill.dtype != np.float32
                or target.dtype != np.float32
            ):
                raise ValueError(f"Unexpected layout in {name}")
            fractional = 0
            for idx, sim in enumerate(h["name"].asstr()):
                f, z = fill[idx, 0], target[idx, 0]
                if any(
                    not np.isfinite(arr).all() or not 0 <= arr.min() < arr.max() <= 1
                    for arr in [f, z]
                ):
                    raise ValueError(f"Invalid pair {name}:{idx}")
                fractional += int(np.any((f > 0) & (f < 1)))
                core = f[32:288]
                match = re.fullmatch(r"2D_porous_(\d+)_(\d+)\.vti(\d*)", sim)
                if not match:
                    raise ValueError(f"Unrecognized source identifier {sim}")
                rows.append(
                    {
                        "file": name,
                        "row": idx,
                        "domain": domain,
                        "split": split,
                        "simulation": sim,
                        "id": int(match[1]),
                        "exact": fingerprint(f),
                        "d4_full": invariant_hash(f),
                        "d4_core": invariant_hash(core),
                        "d4_core_threshold": invariant_hash(core >= 0.5),
                    }
                )
                ys.append(pressure(z, bounds).astype("float32").ravel())
                for block, desc in xs.items():
                    desc.append(features(f, block))
            audit[name] = {
                "sha256": entry["sha256"],
                "bytes": entry["size"],
                "bounds": bounds.tolist(),
                "shape": list(fill.shape),
                "dtype": str(fill.dtype),
                "fractional_fill_rows": fractional,
            }
        print("Verified", name, flush=True)
    return rows, {b: np.asarray(x) for b, x in xs.items()}, np.asarray(ys), audit


def assign_groups(rows, near):
    sets = DisjointSet(range(len(rows)))
    seen = {}
    for i, row in enumerate(rows):
        for key in KEYS:
            other = seen.setdefault((key, row[key]), i)
            sets.merge(other, i)
    for pair in near["pairs_passing"]:
        sets.merge(pair["left_index"], pair["right_index"])
    for group in sets.subsets():
        identity = min(rows[i]["d4_core"] for i in group)
        for i in group:
            rows[i]["group"] = identity
        if len({rows[i]["split"] for i in group}) != 1:
            raise ValueError(f"Cross-release-split group {identity}")
    train = [r for r in rows if r["split"] == "train"]
    held = set()
    for domain in DOMAINS:
        # Hold out entire geometry groups in a stable order independent of targets.
        groups = sorted({r["group"] for r in train if r["domain"] == domain})
        held.update(groups[: round(len(groups) / 8)])
    for r in rows:
        r["group_split"] = (
            "official_validation"
            if r["split"] != "train"
            else "internal_dev"
            if r["group"] in held
            else "internal_train"
        )


def fit_model(ys, xs, indices, out):
    start = time.perf_counter()
    y = ys[indices]
    mean = y.mean(0, dtype=np.float64).astype(np.float32)
    y -= mean
    # Truncated randomized SVD of the original stored-grid targets (all cells).
    _, _, basis = randomized_svd(y, n_components=RANK, n_iter=2, random_state=SEED)
    coeff = y @ basis.T
    state = {"mean": mean.reshape(320, 256), "basis": np.ascontiguousarray(basis)}
    for block, x in xs.items():
        xtrain = x[indices]
        center, scale = xtrain.mean(0), xtrain.std(0)
        scale[scale < 1e-10] = 1
        reg = Ridge(alpha=ALPHA, solver="cholesky").fit(
            (xtrain - center) / scale, coeff
        )
        state.update(
            {
                f"center{block}": center,
                f"scale{block}": scale,
                f"weights{block}": reg.coef_,
                f"bias{block}": reg.intercept_,
            }
        )
    fit_seconds = time.perf_counter() - start
    np.savez_compressed(out, **state)
    return fit_seconds


def predict(state, fill, name):
    if name == "zero":
        return np.zeros_like(fill)
    if name == "mean":
        return state["mean"]
    block = 1 if name == "pod_ridge" else 4
    x = (features(fill, block) - state[f"center{block}"]) / state[f"scale{block}"]
    coeff = state[f"weights{block}"] @ x + state[f"bias{block}"]
    return state["mean"] + (coeff.astype("float32") @ state["basis"]).reshape(
        fill.shape
    )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["fit"], r["model"], r["domain"])].append(r)
    results = []
    for (fit, model, domain), group in groups.items():
        summary = {
            "fit": fit,
            "model": model,
            "domain": domain,
            "rows": len(group),
            "groups": len({r["group"] for r in group}),
        }
        for key in METRICS:
            values = np.array([r[key] for r in group])
            for label, val in zip(
                ["mean", "p50", "p90"],
                [values.mean(), *np.quantile(values, [0.5, 0.9])],
            ):
                summary[key + "_" + label] = val
        summary["inference_ms_p50"] = np.median([r["inference_ms"] for r in group])
        results.append(summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/dual_a_cpu")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
    rows, xs, ys, audit = collect(args.data)
    near = find_pairs(args.data, rows)
    (dest / "near_duplicates.json").write_text(
        json.dumps(near, indent=2) + "\n", encoding="utf8"
    )
    assign_groups(rows, near)
    write_csv(dest / "manifest.csv", rows)
    run_meta = {
        "files": audit,
        "group_counts": dict(Counter(r["group_split"] for r in rows)),
        "cross_split_overlap": {},
        "fits": {},
        "seed": SEED,
        "pod_rank": RANK,
        "ridge_alpha": ALPHA,
    }
    for k in KEYS:
        tr = {r[k] for r in rows if r["split"] == "train"}
        va = {r[k] for r in rows if r["split"] != "train"}
        run_meta["cross_split_overlap"][k] = len(tr & va)
    scored = []
    for fit in (*DOMAINS, "combined", "internal_group"):
        train = [
            i
            for i, r in enumerate(rows)
            if r["split"] == "train"
            and (fit not in DOMAINS or r["domain"] == fit)
            and (fit != "internal_group" or r["group_split"] == "internal_train")
        ]
        dev = [
            r
            for r in rows
            if r["group_split"]
            == ("internal_dev" if fit == "internal_group" else "official_validation")
        ]
        path = dest / (fit + ".npz")
        elapsed = fit_model(ys, xs, train, path)
        with np.load(path) as loaded:
            state = {key: loaded[key] for key in loaded}
        for name in sorted({r["file"] for r in dev}):
            with h5py.File(args.data / name) as h:
                for r in (r for r in dev if r["file"] == name):
                    i = r["row"]
                    fill, z = h["input/fill"][i, 0], h["output/p"][i, 0]
                    for model in ["zero", "mean", "pod_ridge", "pod_ridge_project4"]:
                        tick = time.perf_counter()
                        pred = predict(state, fill, model)
                        ms = (time.perf_counter() - tick) * 1000
                        scored.append(
                            dict(
                                fit=fit,
                                model=model,
                                file=name,
                                row=i,
                                domain=r["domain"],
                                group=r["group"],
                                inference_ms=ms,
                                **field_scores(pred, z, fill, h["bounds"][:]),
                            )
                        )
        run_meta["fits"][fit] = {
            "train_rows": len(train),
            "groups": len({rows[i]["group"] for i in train}),
            "eval_rows": len(dev),
            "train_by_domain": dict(Counter(rows[i]["domain"] for i in train)),
            "fit_seconds": elapsed,
            "archive_bytes": path.stat().st_size,
            "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "native_pod_parameter_bytes": sum(
                v.nbytes for k, v in state.items() if not k.endswith("4")
            ),
        }
        print(fit, len(train), round(elapsed, 2), flush=True)
    write_csv(dest / "scores.csv", scored)
    write_csv(dest / "summary.csv", summarize(scored))
    group_rows = defaultdict(list)
    for r in scored:
        group_rows[(r["fit"], r["model"], r["domain"], r["group"])].append(r)
    by_group = []
    for (fit, model, domain, group), samples in group_rows.items():
        row = {
            "fit": fit,
            "model": model,
            "domain": domain,
            "group": group,
            "rows": len(samples),
        }
        row.update({k: np.mean([s[k] for s in samples]) for k in METRICS})
        by_group.append(row)
    write_csv(dest / "group_scores.csv", by_group)
    run_meta["wall_seconds"] = time.perf_counter() - run_start
    (dest / "run.json").write_text(
        json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
