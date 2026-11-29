"""Inspect LightGBM error across train-defined K ranges and held-out ordinals."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/dual_b_models/final_stb"


def main():
    split = pd.read_csv(OUT / "split_features.csv")
    manifest = pd.read_csv(ROOT / "data/metadata/dual_b_rows_stb.tsv", sep="\t")
    rows = split.merge(
        manifest[["sample_id", "published_k"]], on="sample_id", validate="1:1"
    )
    train = rows.loc[rows.eligible & rows.split.eq("train"), "published_k"]
    low, high = train.quantile([1 / 3, 2 / 3])
    metrics, predictions = [], {}
    for name, folder in [("raw", OUT), ("log", OUT / "log_target")]:
        data = pd.read_csv(folder / "predictions.csv.gz")
        data = data.query(
            "model == 'lightgbm' and experiment == 'group_holdout' and split == 'internal'"
        ).copy()
        data["absolute_error"] = np.abs(data.predicted_k - data.published_k)
        data["percent_error"] = 100 * data.absolute_error / data.published_k
        data["K_band"] = pd.cut(
            data.published_k,
            [-np.inf, low, high, np.inf],
            labels=["low", "middle", "high"],
        )
        for band, part in data.groupby("K_band", observed=True):
            metrics.append(
                {
                    "target": name,
                    "band": band,
                    "train_cut_low": low,
                    "train_cut_high": high,
                    "n": len(part),
                    "mae": part.absolute_error.mean(),
                    "mape_pct": part.percent_error.mean(),
                    "median_pct": part.percent_error.median(),
                    "p90_pct": part.percent_error.quantile(0.9),
                }
            )
        predictions[name] = data
    pd.DataFrame(metrics).to_csv(OUT / "error_by_k_band.csv", index=False)
    paired = predictions["raw"].merge(
        predictions["log"],
        on=["sample_id", "group"],
        validate="1:1",
        suffixes=("_raw", "_log"),
    )
    rng = np.random.default_rng(42)
    intervals = []
    for metric in ["absolute_error", "percent_error"]:
        paired["change"] = paired[metric + "_log"] - paired[metric + "_raw"]
        groups = paired.groupby("group").change.agg(["sum", "size"])
        draws = rng.integers(len(groups), size=(5000, len(groups)))
        changes = groups["sum"].to_numpy()[draws].sum(1) / groups["size"].to_numpy()[
            draws
        ].sum(1)
        intervals.append(
            {
                "metric": metric,
                "groups": len(groups),
                "images": len(paired),
                "log_minus_raw": paired.change.mean(),
                "lower95": np.quantile(changes, 0.025),
                "upper95": np.quantile(changes, 0.975),
                "replicates": len(changes),
            }
        )
    pd.DataFrame(intervals).to_csv(OUT / "paired_intervals.csv", index=False)


if __name__ == "__main__":
    main()
