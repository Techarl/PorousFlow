"""Summarize fixed-prediction errors on paired grids and references meeting the mesh criterion."""

from pathlib import Path

import numpy as np
import pandas as pd

from g7_report_results import table

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "reports/g7_mesh_models/all"
ROLES = {
    "test_id": "New QSGS/RSPM",
    "test_family": "New Voronoi",
    "test_porosity": "High porosity",
    "test_topology": "Coarse-severed",
}
MODELS = (
    "fill_drop",
    "sdf_drop",
    "fill_mixed",
    "cnn_drop",
    "geometry_log_ridge_profile",
    "geometry_amplitude_pod",
)
METRICS = {"core_rmse": "Core RMSE", "drop_abs": "Drop MAE"}


def lowest(values):
    names = {
        "geometry_amplitude_pod": "Geometry POD",
        "geometry_log_ridge_profile": "Geometry ridge",
    }
    tied = values[np.isclose(values, values.min(), rtol=1e-12, atol=0)].index
    return " / ".join(names.get(k, k) for k in tied)


def main():
    membership = pd.read_csv(DIR / "eligibility.csv")
    means = pd.read_csv(DIR / "paired_means.csv")
    paired = pd.read_csv(DIR / "paired_effects.csv")
    finest = pd.read_csv(DIR / "finest_supported_effects.csv")
    quality = pd.read_csv(DIR / "finest_supported_means.csv")
    ratios = pd.read_csv(DIR / "model_vs_numerical_difference.csv")
    lines = [
        "# How pressure-prediction findings change with the numerical reference",
        "",
        "The x2 and x4 comparisons score each fixed archived prediction twice on common physics-qualified geometries. "
        "The final sensitivity population also requires the finest attempted consecutive pair to pass physics at both levels and agree within 5% in both R and the active-core field. "
        "It is scored against the finer field of that pair. All relative drop denominators use the original training floor. "
        "[Per-geometry eligibility](eligibility.csv) · [Numerical sensitivity protocol](../../../research/g7_reference_sensitivity.md)",
        "",
    ]
    enrollment = []
    for role, d in membership.groupby("split"):
        accepted = d[d.finest_pair_supported]
        enrollment.append(
            dict(
                population=ROLES.get(role, role),
                assigned=len(d),
                both=d.eligible_both.sum(),
                supported=len(accepted),
                x4=(accepted.finest_attempt == 4).sum(),
                x8=(accepted.finest_attempt == 8).sum(),
                x16=(accepted.finest_attempt == 16).sum(),
            )
        )
    lines.extend(
        [
            table(
                pd.DataFrame(enrollment),
                {
                    "population": "Population",
                    "assigned": "Assigned",
                    "both": "Paired x2/x4",
                    "supported": "Finest supported",
                    "x4": "Scored x4",
                    "x8": "Scored x8",
                    "x16": "Scored x16",
                },
            ),
            "",
            "## Two primary contrasts",
            "",
            "Entries give percentage change in mean absolute error relative to the ordinary core-plus-drop FNO. "
            "The two paired-grid columns use identical geometries. The finest-supported column can use a different subset. "
            "Its interval gives the raw pressure-unit change from 5,000 whole-group bootstrap draws. "
            "A supported beneficial effect requires all three paired seed estimates below zero and an interval entirely below zero.",
            "",
        ]
    )
    index = ["population", "comparison", "metric"]
    parts = paired[
        paired.population.isin(ROLES)
        & paired.metric.isin(METRICS)
        & (paired.order == "primary")
    ]
    comparison = parts.pivot(
        index=index, columns="target_factor", values="percent_change"
    ).rename(columns={2: "x2", 4: "x4"})
    end = finest[
        finest.population.isin(ROLES)
        & finest.metric.isin(METRICS)
        & (finest.order == "primary")
    ]
    view = comparison.join(
        end.set_index(index)[
            ["n", "percent_change", "low95", "high95", "consistent_improvement"]
        ]
    ).reset_index()
    view["population"] = view.population.map(ROLES)
    view["comparison"] = view.comparison.map(
        {
            "SDF at core plus drop": "Add SDF",
            "Amplitude balance at core plus drop": "Balance amplitude",
        }
    )
    view["metric"] = view.metric.map(METRICS)
    view["support"] = view.consistent_improvement.map({True: "Yes", False: "No"})
    lines.extend(
        [
            table(
                view,
                {
                    "population": "New population",
                    "comparison": "Contrast",
                    "metric": "Endpoint",
                    "x2": "Paired x2 Δ %",
                    "x4": "Paired x4 Δ %",
                    "n": "Finest n",
                    "percent_change": "Finest Δ %",
                    "low95": "Low 95%",
                    "high95": "High 95%",
                    "support": "Consistent gain",
                },
            ),
            "",
            "[All paired effects](paired_effects.csv) · [Change of effect between meshes](paired_effect_mesh_interaction.csv) · [Finest supported effects](finest_supported_effects.csv)",
            "",
            "## Absolute ability and numerical scale",
            "",
            "Errors are per-geometry averages across fitted seeds. Relative core error is ordinary nonfloored L2. "
            "The last two columns show how often the mixed FNO's absolute error against x4 exceeds the x2→x4 difference, and the median of their per-case ratio on the paired population. "
            "This ratio compares two measured errors and carries no continuum error bound.",
            "",
        ]
    )
    ranks = []
    for role, label in ROLES.items():
        sub = quality[quality.split == role].set_index("model")
        grid = means[(means.split == role) & means.model.isin(MODELS)]
        ratio = ratios[
            (ratios.split == role) & (ratios.model == "fill_mixed")
        ].set_index("metric")
        for metric, title in METRICS.items():
            by = grid.pivot(index="model", columns="target_factor", values=metric)
            ranks.append(
                {
                    "group": label,
                    "endpoint": title,
                    "base": lowest(by[2]),
                    "refined": lowest(by[4]),
                    "mixed": sub.loc["fill_mixed", metric],
                    "ridge": sub.loc["geometry_log_ridge_profile", metric],
                    "fraction": ratio.loc[
                        metric, "fraction_model_error_above_mesh_difference"
                    ],
                    "factor": ratio.loc[metric, "median_ratio_model_to_mesh"],
                }
            )
    lines.extend(
        [
            table(
                pd.DataFrame(ranks),
                {
                    "group": "New population",
                    "endpoint": "Metric",
                    "base": "Lowest at x2¹",
                    "refined": "Lowest at x4¹",
                    "mixed": "Finest mixed FNO error",
                    "ridge": "Finest ridge error",
                    "fraction": "Fraction above mesh difference",
                    "factor": "Median ratio",
                },
            ),
            "",
            "¹ Lowest among the four specified neural comparators and two geometry predictors. The two geometry predictors share the same tap amplitude. Ties within relative tolerance 10⁻¹² share a cell. "
            "The full files also include zero and training statistics, all other neural recipes, and geometric comparators refitted at x2 and x4 on identical training cases. "
            "[Fixed model and refitted baseline means](paired_means.csv) · [Ratios by endpoint](model_vs_numerical_difference.csv) · [Supported absolute, relative and resistance errors](finest_supported_means.csv)",
            "",
            "[Return to main findings](../../g7_research.md)",
            "",
        ]
    )
    (DIR / "results.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
