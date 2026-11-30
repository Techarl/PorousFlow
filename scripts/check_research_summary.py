"""Recalculate the pressure and permeability comparisons without fitting any model."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
from dual_a_deep_train import Fields
from dual_b_models import NAMES

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEEDS = (42, 43, 44)


def check_pressure_encoding(data):
    inputs = json.loads((REPORTS / "dual_a_deep/combined/inputs.json").read_bytes())
    manifest = pd.read_csv(REPORTS / "dual_a_cpu/manifest.csv")
    for name, expected in inputs["sources"].items():
        path = data / name
        with path.open("rb") as source:
            np.testing.assert_equal(
                hashlib.file_digest(source, "sha256").hexdigest(), expected
            )
        with h5py.File(path) as source:
            offset, scale, exponent, low, high = source["bounds"][:]
            np.testing.assert_equal([offset, scale, exponent], [0, 1, 0.5])
            rows = manifest.loc[manifest.file.eq(name)].sort_values("row")
            fields = Fields(rows.to_dict("records"), {name: source}, False)
            np.testing.assert_array_equal(rows.row, np.arange(len(source["output/p"])))
            for i in range(len(fields)):
                fill, target = fields[i]
                z = source["output/p"][i, 0].astype(np.float64)
                if not np.isfinite(z).all() or z.min() < 0:
                    raise ValueError(f"Invalid encoded pressure in {name} row {i}")
                p = (low + (high - low) * z**2 - 1) / 3
                np.testing.assert_array_equal(
                    target[0].numpy(), (p / 0.01).astype(np.float32)
                )
                np.testing.assert_array_equal(
                    fill[0].numpy(), source["input/fill"][i, 0]
                )
            print(
                f"{name}: verified {len(fields)} fields, density bounds [{low:.10f}, {high:.10f}]"
            )


def check_paired_fields():
    directory = REPORTS / "final_a"
    valid = pd.read_csv(REPORTS / "dual_a_cpu/manifest.csv").query(
        "group_split == 'official_validation'"
    )
    for control, prefix in [("smooth_fill", ""), ("smooth_matched", "init_matched_")]:
        published = pd.read_csv(directory / f"{prefix}paired_changes.csv").set_index(
            ["domain", "seed", "metric"]
        )
        for domain, n in [("smooth", 100), ("rough", 57)]:
            membership = valid[valid.domain.eq(domain)].set_index("group").sort_index()
            np.testing.assert_equal(len(membership), n)
            tables = {}
            for model in [control, "combined_fill"]:
                for seed in SEEDS:
                    path = directory / str(seed)
                    if seed == 42 and model != "smooth_matched":
                        path = REPORTS / "dual_a_deep/combined"
                    data = pd.read_csv(path / f"{model}.csv")
                    aligned = (
                        data[data.domain.eq(domain)].set_index("group").sort_index()
                    )
                    np.testing.assert_array_equal(aligned.index, membership.index)
                    np.testing.assert_array_equal(aligned.row, membership.row)
                    tables[model, seed] = aligned
            draws = np.random.default_rng(42).integers(n, size=(4000, n))
            for metric in [
                "fluid_rmse",
                "drop_abs_error",
                "fluid_relative_l2",
                "encoded_rmse",
            ]:
                a, b = (
                    np.stack([tables[model, seed][metric] for seed in SEEDS])
                    for model in [control, "combined_fill"]
                )
                for seed, x, y in zip(
                    [*SEEDS, "three_seed_mean"],
                    [*a, a.mean(0)],
                    [*b, b.mean(0)],
                    strict=True,
                ):
                    delta = y - x
                    boot = delta[draws].mean(1)
                    reduction = -100 * delta.mean() / x.mean()
                    bounds = np.quantile(-100 * boot / x[draws].mean(1), [0.025, 0.975])
                    row = published.loc[(domain, str(seed), metric)]
                    np.testing.assert_allclose(
                        [
                            x.mean(),
                            y.mean(),
                            delta.mean(),
                            reduction,
                            *np.quantile(boot, [0.025, 0.975]),
                            *bounds,
                        ],
                        row[
                            [
                                "smooth_only",
                                "combined",
                                "difference",
                                "reduction_percent",
                                "group_bootstrap_diff_lo",
                                "group_bootstrap_diff_hi",
                                "group_bootstrap_reduction_percent_lo",
                                "group_bootstrap_reduction_percent_hi",
                            ]
                        ],
                        atol=1e-9,
                        rtol=1e-9,
                    )
                    if seed == "three_seed_mean" and metric == "fluid_rmse":
                        print(
                            f"{control}, {domain}: RMSE reduction {reduction:.2f}% [{bounds[0]:.2f}, {bounds[1]:.2f}]"
                        )


def check_metrics(rows, reference):
    y, pred = rows.published_k.to_numpy(), rows.predicted_k.to_numpy()
    errors = np.abs(y - pred)
    percent = 100 * errors / y
    positive = pred > 0
    r2 = (
        1 - (errors**2).sum() / ((y - y.mean()) ** 2).sum()
        if len(y) > 1 and np.ptp(y)
        else np.nan
    )
    log_mae = (
        np.abs(np.log(y[positive]) - np.log(pred[positive])).mean()
        if positive.any()
        else np.nan
    )
    cols = [
        "n",
        "n_log_valid",
        "mae",
        "median_ape_pct",
        "p90_ape_pct",
        "mape_pct",
        "r2",
        "log_mae_positive",
    ]
    expected = [
        len(y),
        positive.sum(),
        errors.mean(),
        np.median(percent),
        np.quantile(percent, 0.9),
        percent.mean(),
        r2,
        log_mae,
    ]
    np.testing.assert_allclose(
        reference[cols].astype(float), expected, rtol=1e-7, atol=1e-9
    )


def check_internal_strata():
    directory = REPORTS / "final_b"
    geometry = pd.read_csv(directory / "eval_geometries.csv.gz").query(
        "split == 'internal'"
    )
    scores = pd.read_csv(directory / "matched_predictions.csv.gz")
    data = scores.merge(
        geometry[["sample_id", "family", "published_k"]],
        on=["sample_id", "published_k"],
        validate="many_to_one",
    )
    if (
        len(data) != 9 * 675
        or data.duplicated(["model", "sample_id"]).any()
        or data.model.nunique() != 9
    ):
        raise ValueError("Unexpected test population")
    data["k_exponent"] = np.floor(np.log10(data.published_k)).astype(int)
    expanded = pd.concat([data, data.assign(family="all")])
    cases = [
        (
            data,
            ["model"],
            pd.read_csv(directory / "cohort_metrics.csv").query("cohort == 'internal'"),
        ),
        (
            data,
            ["model", "family"],
            pd.read_csv(directory / "synthetic_family.csv").query(
                "split == 'internal'"
            ),
        ),
        (
            expanded,
            ["model", "family", "k_exponent"],
            pd.read_csv(directory / "internal_family_k_decade.csv"),
        ),
    ]
    for panel, keys, summary in cases:
        reference = summary.set_index(keys)
        groups = panel.groupby(keys[0] if len(keys) == 1 else keys)
        np.testing.assert_equal(set(reference.index), set(groups.groups))
        for key, rows in groups:
            check_metrics(rows, reference.loc[key])
        print(
            f"Verified {len(reference)} internal strata grouped by {', '.join(keys)}."
        )


def check_voronoi():
    directory = REPORTS / "dual_b_models/final_stb"
    features = (
        pd.read_csv(directory / "split_features.csv")
        .query("split == 'internal' and family == 'Voronoi'")
        .set_index("sample_id")
        .sort_index()
    )
    np.testing.assert_equal(len(features), 225)
    truth = None
    for target, path in [("raw", directory), ("log", directory / "log_target")]:
        scores = pd.read_csv(path / "predictions.csv.gz").query(
            "split == 'internal' and family == 'Voronoi' and model == 'lightgbm'"
        )
        for experiment in ["group_holdout", "unseen_Voronoi"]:
            rows = (
                scores[scores.experiment.eq(experiment)]
                .set_index("sample_id")
                .sort_index()
            )
            np.testing.assert_array_equal(rows.index, features.index)
            if truth is None:
                truth = rows.published_k.to_numpy()
            np.testing.assert_array_equal(rows.published_k, truth)
            regressor = joblib.load(
                path
                / "fits"
                / f"published_sensitivity_{experiment}_lightgbm_{target}.joblib"
            )
            values = regressor.predict(features[NAMES])
            k = np.exp(values) if target == "log" else values
            np.testing.assert_allclose(k, rows.predicted_k, atol=1e-14, rtol=1e-9)
            print(
                f"Voronoi {experiment}, {target}, same {len(k)} targets: MAPE {np.mean(100 * np.abs(k - truth) / truth):.2f}%"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandstone", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    check_pressure_encoding(args.sandstone)
    check_paired_fields()
    check_internal_strata()
    check_voronoi()
