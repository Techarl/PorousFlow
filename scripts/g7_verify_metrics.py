"""Reconcile published native-pressure results from native fields and archived predictions."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
CORE = slice(16, 144)
UP = slice(4, 12)
DOWN = slice(148, 156)
Q_COMMAND = 32e-6


def read(path):
    return json.loads(path.read_bytes())


def sha(path, text=False):
    if text:
        return hashlib.sha256(
            path.read_bytes().replace(bytes([13, 10]), bytes([10]))
        ).hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tap(field):
    height = field.shape[1]
    if height not in (32, 128) or field.shape[0] != 5 * height // 4:
        raise ValueError("Unexpected physical fixture dimensions")
    step = height // 32
    return float(
        field[step : 3 * step].mean(dtype="f8")
        - field[37 * step : 39 * step].mean(dtype="f8")
    )


def metrics(field, p, active, q, limits):
    x = field.astype("f8")
    truth = tap(p)
    observed = tap(x)
    err = observed - truth
    height = field.shape[1]
    core = slice(height // 8, 9 * height // 8)
    m = active[core]
    ref = p[core][m]
    e = x[core][m] - ref
    amp = ref * (err / truth)
    shape = e - amp
    rmse = np.sqrt(np.mean(e**2))
    rms = np.sqrt(np.mean(ref**2))
    target = truth / q
    pred = observed / Q_COMMAND
    return dict(
        core_rmse=rmse,
        core_rel=rmse / rms,
        core_rel_floored=rmse / max(rms, limits["rms_floor"]),
        core_rms_true=rms,
        core_clamped=rms < limits["rms_floor"],
        full_rmse=np.sqrt(np.mean((x - p) ** 2)),
        full_rel=np.linalg.norm(x - p) / max(np.linalg.norm(p), 1e-30),
        drop_true=truth,
        drop_pred=observed,
        drop_error=err,
        drop_abs=abs(err),
        drop_rel=abs(err) / max(abs(truth), limits["drop_floor"]),
        drop_clamped=abs(truth) < limits["drop_floor"],
        negative_drop=observed < 0,
        q_actual=q,
        q_imposed=Q_COMMAND,
        R_true=target,
        R_pred=pred,
        R_abs=abs(pred - target),
        R_rel=abs(pred - target) / max(abs(target), limits["resistance_floor"]),
        amplitude_component_mse=np.mean(amp**2),
        shape_component_mse=np.mean(shape**2),
        amplitude_shape_cross_mse=2 * np.mean(shape * amp),
    )


def simple_fields(solid, active, r, weights, fit):
    pore = ~solid[CORE]
    open_x = pore.mean(axis=1)
    desc = np.array(
        [
            pore.mean(),
            open_x.min(),
            1 / np.mean(1 / np.maximum(open_x, 1 / 128)),
            (
                np.count_nonzero(np.diff(pore, axis=0))
                + np.count_nonzero(np.diff(pore, axis=1))
            )
            / pore.size,
            r["clearance_px"] / 128,
        ]
    )
    template = (~solid) * (151.5 - np.arange(solid.shape[0]))[:, None] / 144
    amplitude = np.exp(
        fit["log_intercept"] + ((desc - fit["xmean"]) / fit["xstd"]) @ fit["weights"]
    )
    x = np.r_[solid[CORE].reshape(8, 16, 8, 16).mean((1, 3)).ravel(), desc]
    z = (x - weights["shape_xmean"]) / weights["shape_xstd"]
    shape = weights["shape_center"] + (
        (z @ weights["shape_weights"] + weights["shape_bias"]) @ weights["shape_basis"]
    ).reshape(solid.shape)
    shape = shape - shape[DOWN].mean()
    shape = shape - tap(shape) * template
    return {
        "zero": np.zeros_like(template),
        "train_mean_field": np.where(active, weights["mean_field"], 0),
        "mean_drop_profile": np.where(active, fit["mean_drop"] * template, 0),
        "geometry_log_ridge_profile": np.where(active, amplitude * template, 0),
        "geometry_amplitude_pod": np.where(active, amplitude * (template + shape), 0),
    }


def compare(df, index, observed, seen, largest):
    if index in seen:
        raise ValueError("Duplicate member-case")
    seen.add(index)
    actual = df.loc[index]
    for key, expected in observed.items():
        a = float(actual[key])
        b = float(expected)
        if not np.isclose(a, b, rtol=2e-9, atol=3e-15):
            raise ValueError(f"Mismatch {index} {key}: archived={a}, recomputed={b}")
        largest[key] = max(largest.get(key, 0), abs(a - b))


def paired_effects(results, metadata, frame):
    cases = frame.reset_index()
    rows = 0
    for rec in results.itertuples():
        if rec.order != "primary":
            continue
        base = "fill_drop"
        other = "sdf_drop" if rec.comparison.startswith("SDF") else "fill_mixed"
        d = cases[
            (cases.split == rec.population) & cases.model.isin([base, other])
        ].pivot(index=["sample_id", "seed"], columns="model", values=rec.metric)
        dif = d[other] - d[base]
        group = dif.unstack("seed").mean(axis=1)
        if set(dif.index.get_level_values("seed")) != {42, 43, 44}:
            raise ValueError("Seed coverage")
        np.testing.assert_allclose(
            [rec.delta, rec.baseline, rec.candidate],
            [group.mean(), d[base].mean(), d[other].mean()],
            rtol=1e-8,
            atol=2e-15,
        )
        for seed, value in dif.groupby(level="seed").mean().items():
            np.testing.assert_allclose(
                getattr(rec, f"seed{seed}_delta"), value, rtol=1e-8, atol=2e-15
            )
        if rec.population.startswith("real_dev") or rec.groups < 2:
            if not (np.isnan(rec.low95) and np.isnan(rec.high95)):
                raise ValueError("Interval reported for unreplicated groups")
        else:
            grouped = (
                pd.DataFrame(
                    {
                        "g": [metadata[k]["group_id"] for k in group.index],
                        "v": group.to_numpy(),
                    }
                )
                .groupby("g")
                .v
            )
            aug = grouped.agg(["sum", "count"])
            keys = np.random.default_rng(6101).integers(len(aug), size=(5000, len(aug)))
            boot = aug["sum"].to_numpy()[keys].sum(1) / aug["count"].to_numpy()[
                keys
            ].sum(1)
            np.testing.assert_allclose(
                np.quantile(boot, [0.025, 0.975]),
                [rec.low95, rec.high95],
                rtol=1e-8,
                atol=2e-15,
            )
        rows += 1
    return rows


def verify(root):
    modeldir = root / "reports/g7_models/native"
    evalrec = read(modeldir / "evaluation.json")
    sel = read(modeldir / "selection.json")
    if (
        sha(modeldir / "selection.json", True) != evalrec["selection_sha256"]
        or sel["heldout_labels_opened"] != 0
    ):
        raise ValueError("Wrong model selection seal")
    split = root / sel["split_path"]
    if sha(split, True) != sel["split_sha256"]:
        raise ValueError("Wrong split")
    population = {r["id"]: r for r in read(split)["rows"]}
    tag = "expanded" if "expanded" in split.name else "initial"
    br = read(root / f"reports/g7_native_baselines/{tag}/fit.json")
    weights_path = root / br["weights"]
    if sha(weights_path) != br["weights_sha256"]:
        raise ValueError("Baseline weights changed")
    weights = dict(np.load(weights_path))
    fd = br["fit"]["simple"]
    data = {}
    for role, records in evalrec["labels"].items():
        for key, digest in records.items():
            d = root / "artifacts/g7_reference/labels" / key
            f = d / "fields.npz"
            rs = read(d / "result.json")
            if (
                rs["fields_sha256"] != digest
                or sha(f) != digest
                or population[key]["split"] != role
            ):
                raise ValueError("Reference/role conflict")
            with np.load(f) as fields:
                data[key] = (
                    fields["pressure"],
                    fields["active"],
                    fields["solid"],
                    float(fields["Q_faces"][-1]),
                )
            p, active, solid, q = data[key]
            if (
                p.shape != (160, 128)
                or not np.isclose(q, Q_COMMAND, rtol=1e-7, atol=1e-15)
                or abs(p[DOWN].mean()) > 1e-12
                or np.any(p[~active] != 0)
            ):
                raise ValueError("Native pressure or flux support")
    for m in sel["members"]:
        path = root / m["checkpoint"]
        if sha(path) != m["weights_sha256"]:
            raise ValueError("Bad network weights")
    tabledir = root / "reports/g7_results/native"
    df = (
        pd.read_parquet(tabledir / "members.parquet")
        .set_index(["sample_id", "model", "seed"])
        .sort_index()
    )
    if not df.index.is_unique:
        raise ValueError("Nonunique result index")
    seen = set()
    largest = {}
    hybrids = {}
    for recipe, suffix in (
        ("fill_drop", ""),
        ("sdf_drop", "_sdf_drop"),
        ("fill_mixed", "_fill_mixed"),
    ):
        path = tabledir / f"geometry_amplitude_neural_shape{suffix}.parquet"
        if path.is_file():
            rows = (
                pd.read_parquet(path)
                .set_index(["sample_id", "model", "seed"])
                .sort_index()
            )
            if not rows.index.is_unique:
                raise ValueError("Repeated residual diagnostic member")
            hybrids[recipe] = (rows, set())
    hybrid_errors = {}
    ridge_amplitudes = {}
    for key, (p, active, solid, q) in data.items():
        sample = population[key]
        for name, pred in simple_fields(solid, active, sample, weights, fd).items():
            obs = metrics(pred, p, active, q, fd)
            if name == "zero" and not np.isclose(obs["core_rel"], 1):
                raise ValueError("Zero baseline must give unit relative error")
            if name == "geometry_log_ridge_profile":
                ridge_amplitudes[key] = tap(pred)
            compare(df, (key, name, 0), obs, seen, largest)
    for name, digest in evalrec["export_sha256"].items():
        path = root / name
        if sha(path) != digest:
            raise ValueError("Corrupt sealed prediction")
        m = re.fullmatch(r"(.+)-(42|43|44)-(.+)", path.stem)
        if not m:
            raise ValueError("Bad export name")
        model, seed, role = m.group(1), int(m.group(2)), m.group(3)
        with np.load(path) as cache:
            ids = cache["sample_id"].tolist()
            if set(ids) != set(evalrec["labels"][role]):
                raise ValueError("Export population differs")
            for key, pred in zip(ids, cache["pressure"], strict=True):
                p, active, _, q = data[key]
                compare(
                    df,
                    (key, model, seed),
                    metrics(pred, p, active, q, fd),
                    seen,
                    largest,
                )
                if model in hybrids:
                    hybrid, hybrid_seen = hybrids[model]
                    # Both active tap slabs contain only open fluid. Their unit profile differs by one.
                    unit = active * ((151.5 - np.arange(len(active))) / 144.0)[:, None]
                    amplitude = ridge_amplitudes[key]
                    ridge = amplitude * unit
                    corrected = pred.astype("f8") + (amplitude - tap(pred)) * unit
                    for label, field in (
                        (f"{model}_neural", pred),
                        ("geometry_amplitude_neural_residual", corrected),
                        ("geometry_amplitude_linear_profile", ridge),
                    ):
                        compare(
                            hybrid,
                            (key, label, seed),
                            metrics(field, p, active, q, fd),
                            hybrid_seen,
                            hybrid_errors,
                        )
    for recipe, (rows, checked) in hybrids.items():
        if checked != set(rows.index):
            raise ValueError(
                f"Incomplete same-amplitude residual diagnostic for {recipe}"
            )
    if set(df.index) != seen:
        raise ValueError("Missing native verification row(s)")
    ensemble_table = (
        pd.read_parquet(tabledir / "ensembles.parquet")
        .set_index(["sample_id", "model", "seed"])
        .sort_index()
    )
    ensemble_seen = set()
    ensemble_largest = {}
    for role, expected_keys in evalrec["labels"].items():
        for model in sorted({m["recipe"] for m in sel["members"]}):
            members = {}
            for seed in (42, 43, 44):
                path = (
                    root
                    / f"artifacts/g7_models/native/exports/{model}-{seed}-{role}.npz"
                )
                with np.load(path) as f:
                    for key, field in zip(f["sample_id"], f["pressure"], strict=True):
                        members.setdefault(str(key), []).append(field)
            if set(members) != set(expected_keys):
                raise ValueError("Ensemble population changed")
            for key, fields in members.items():
                if len(fields) != 3:
                    raise ValueError("Incomplete ensemble")
                array = np.stack(fields).astype("f8")
                p, active, _, q = data[key]
                obs = metrics(np.mean(array, axis=0), p, active, q, fd)
                obs["drop_spread"] = np.std([tap(x) for x in array], ddof=1)
                # Per-cell sample standard deviation, then a mean over the active core.
                pixels = array[:, CORE, :][:, active[CORE]]
                deviations = pixels - pixels.mean(axis=0)
                obs["core_spread"] = np.mean(np.sqrt(np.sum(deviations**2, axis=0) / 2))
                compare(
                    ensemble_table,
                    (key, model, -1),
                    obs,
                    ensemble_seen,
                    ensemble_largest,
                )
    if ensemble_seen != set(ensemble_table.index):
        raise ValueError("Missing native ensemble verification rows")
    effects = paired_effects(
        pd.read_csv(tabledir / "paired_effects.csv"), population, df
    )
    return dict(
        selected=len(sel["members"]),
        cases=len(data),
        rows=len(seen),
        per_geometry_outputs=len(largest),
        diagnostic_hybrid_rows=sum(len(checked) for _, checked in hybrids.values()),
        diagnostic_hybrid_rows_by_recipe={k: len(x[1]) for k, x in hybrids.items()},
        diagnostic_hybrid_values_verified=sum(len(x[1]) for x in hybrids.values())
        * len(hybrid_errors),
        diagnostic_hybrid_max_abs_difference_per_metric=hybrid_errors,
        ensemble_rows=len(ensemble_seen),
        ensemble_values_verified=len(ensemble_seen) * len(ensemble_largest),
        ensemble_max_abs_difference_per_metric=ensemble_largest,
        values_verified=len(largest) * len(seen),
        max_abs_difference_per_metric=largest,
        primary_paired_rows_verified=effects,
        zero_relative_core_error=1.0,
        root_scope="Native reference on the sealed split only",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        result = verify(args.root)
    if args.output:
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    print(json.dumps(result, indent=2, allow_nan=False))
