"""Publish human-readable locked-test tables from the paired per-case analysis."""

import pandas as pd
from g6_study_analysis import COMPARISONS, OUT

SPLITS = {
    "test_id": "Unseen QSGS/RSPM",
    "test_family": "Held-out Voronoi",
    "test_porosity": "Higher-porosity QSGS/RSPM",
}
MODELS = {
    "fno_fill_base": "FNO fill / full grid",
    "fno_sdf_base": "FNO fill + SDF / full grid",
    "fno_fill_engineering": "FNO fill / core + drop",
    "fno_sdf_engineering": "FNO fill + SDF / core + drop",
    "cnn": "Multi-scale CNN / core + drop",
    "low_rank": "Predicted rank-8 field",
    "scalar": "Direct drop ridge",
}


def number(value, factor=1):
    return f"{value * factor:.3g}" if pd.notna(value) else "—"


def main():
    summary = pd.read_csv(OUT / "model_summary.csv")
    effects = pd.read_csv(OUT / "paired_effects.csv")
    txt = [
        "# Results on the frozen numerical geometries",
        "",
        "Pressure and drop are in lattice units. Absolute errors below are multiplied by 100,000 to make the displayed figures easier to read. Each geometry has equal weight. Neural model rows average the three separately scored seed results. The p90 column is the mean of the three within-seed 90th percentiles. The two ridge baselines are deterministic. The CNN has two screened learning rates. All model choices used the development split.",
        "",
    ]
    for part, title in SPLITS.items():
        sub = summary[summary.population == part].set_index("model")
        txt.extend(
            [
                f"## {title} ({int(sub.n_geometry.iloc[0])} geometries)",
                "",
                "| Predictor | Core RMSE | Core rel. L2 (%) | Near-wall RMSE | Buffer RMSE | Full RMSE | Drop MAE | Drop bias | Drop p90 abs. |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, model in MODELS.items():
            row = sub.loc[key]
            values = [
                number(row[k], 100 if k == "core_relative_l2" else 1e5)
                for k in (
                    "core_rmse",
                    "core_relative_l2",
                    "near_wall_rmse",
                    "buffer_rmse",
                    "full_rmse",
                    "drop_mae",
                    "drop_bias",
                    "p90_abs_drop",
                )
            ]
            txt.append("| " + " | ".join([model, *values]) + " |")
        txt.append("")
    txt.extend(
        [
            "## Paired changes",
            "",
            "Entries give the percent change in geometry-averaged error and the descriptive 95% paired group-bootstrap interval, scaled by the observed baseline mean. Negative values indicate a lower error. A star marks a reduction at all three seeds with an upper interval below zero. Intervals apply within a particular population. They have no adjustment for multiple comparisons.",
            "",
            "| Contrast | Metric | " + " | ".join(SPLITS.values()) + " |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name, _, _ in COMPARISONS:
        for metric, label in (
            ("core_rmse", "Core RMSE"),
            ("drop_abs_error", "Drop MAE"),
        ):
            cells = [name, label]
            for part in SPLITS:
                row = effects[
                    (effects.population == part)
                    & (effects.contrast == name)
                    & (effects.metric == metric)
                ].iloc[0]
                lo, hi = (
                    row.ci_low * 100 / row.baseline,
                    row.ci_high * 100 / row.baseline,
                )
                star = " ★" if row.consistent_improvement else ""
                cells.append(
                    f"{row.relative_delta_pct:+.1f}% [{lo:+.1f}, {hi:+.1f}]{star}"
                )
            txt.append("| " + " | ".join(cells) + " |")
    txt.extend(
        [
            "",
            "The machine-readable tables include development and individual material parents, weak-drop counts, all seed means, and the actual three-member ensemble readouts. Confidence limits for the two material case series are left empty. [Member summaries](model_summary.csv) · [Per-seed results](per_seed.csv) · [Paired differences](paired_effects.csv) · [Actual ensembles](ensembles.parquet) · [Full-grid metrics](full_field.parquet)",
            "",
        ]
    )
    (OUT / "results.md").write_text("\n".join(txt), encoding="utf8")


if __name__ == "__main__":
    main()
