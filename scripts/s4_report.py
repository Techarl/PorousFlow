"""Regenerate Sprint 4 numerical tables and figure from Git-tracked records only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
S4 = REPORT / "sprint4"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(header, rows):
    render = lambda xs: "| " + " | ".join(map(str, xs)) + " |"
    return "\n".join(
        [render(header), render(["---"] * len(header)), *(render(row) for row in rows)]
    )


def main():
    summary = read(S4 / "summary.json")
    t = []
    aggregates = []
    ranks = []
    transformations = []
    for family in ("standard", "compact"):
        scores = summary[family]
        all_members = []
        for key in [f"{family}-{s}" for s in (42, 43, 44)] + ["ensemble"]:
            s = scores[key]
            meta = (
                read(ROOT / "data/metadata/s4_models" / (key + ".json"))
                if key != "ensemble"
                else {}
            )
            t.append(
                [
                    family,
                    key,
                    f"{s['encoded_rmse']:.5f}",
                    f"{s['gauge_relative_l2']:.4f}",
                    f"{s['drop_mae']:.7f}",
                    f"{s['material_drop_mae']:.7f}",
                    f"{s['field_error_vs_drop']['rho']:.3f}",
                    s["field_error_vs_drop"]["top_hits"],
                    f"{meta['inference_state_bytes'] / 2**20:.2f}"
                    if meta
                    else "three members",
                ]
            )
            if meta:
                all_members.append(
                    [s[k] for k in ("encoded_rmse", "drop_mae", "material_drop_mae")]
                )
        data = np.array(all_members)
        aggregates.append(
            [family, *[f"{c.mean():.7f} ± {c.std(ddof=1):.7f}" for c in data.T]]
        )
        for label in (
            "encoded_spread_vs_encoded_rmse",
            "gauge_spread_vs_gauge_error",
            "drop_spread_vs_drop_error",
        ):
            d = scores["diagnostics"][label]
            ranks.append(
                [family, label, f"{d['rho']:.3f}", f"{d['top_hits']}/{d['k']}"]
            )
        d = scores["diagnostics"]
        transformations.append(
            [
                family,
                f"{d['mean_abs_drop_between_decoding_orders']:.8g}",
                f"{d['mean_density_rmse_between_orders']:.8g}",
            ]
        )
    examples = []
    for family in ("standard", "compact"):
        members = pd.read_parquet(S4 / (family + ".parquet"))
        cohort = members[members.member == "ensemble"].copy()
        cohort["field_rank"] = cohort.encoded_mse.rank(
            ascending=False, method="first"
        ).astype(int)
        cohort["drop_rank"] = cohort.drop_ae.rank(
            ascending=False, method="first"
        ).astype(int)
        for reason, case in (
            ("largest domain drop error", cohort.loc[cohort.drop_ae.idxmax()]),
            ("largest field RMSE", cohort.loc[cohort.encoded_mse.idxmax()]),
        ):
            examples.append(
                [
                    family,
                    reason,
                    case["name"],
                    case.field_rank,
                    case.drop_rank,
                    f"{np.sqrt(case.encoded_mse):.5f}",
                    f"{case.drop_ae:.7f}",
                ]
            )
    ext = pd.read_parquet(S4 / "pilot_predictions.parquet")
    external = []
    for (name, parent), g in ext.groupby(["model", "parent_id"]):
        external.append(
            [
                name,
                parent,
                len(g),
                f"{g.pressure_drop_lattice.min():.7f}",
                f"{g.pressure_drop_lattice.median():.7f}",
                f"{g.pressure_drop_lattice.max():.7f}",
                f"{g.material_pressure_drop_lattice.median():.7f}",
                f"{100 * g.pred_below_zero_fraction.mean():.4f}",
            ]
        )
    fig, axes = plt.subplots(
        1, 2, figsize=(9.6, 4), layout="constrained", sharex=True, sharey=True
    )
    for ax, family in zip(axes, ("standard", "compact"), strict=True):
        df = pd.read_parquet(S4 / (family + ".parquet")).query("member == 'ensemble'")
        ax.scatter(np.sqrt(df.encoded_mse), df.drop_ae, s=16, alpha=0.7)
        ax.set(
            title=family.capitalize() + " FNO ensemble",
            xlabel="Per-geometry encoded field RMSE",
        )
    axes[0].set_ylabel("Absolute domain drop error (lattice pressure)")
    (REPORT / "figures").mkdir(exist_ok=True)
    fig.savefig(REPORT / "figures/s4_field_drop.png", dpi=155)
    plt.close(fig)
    sections = [
        "# Frozen FNO results on Smooth and the Adam development pilot",
        "The official development file has 100 rows. Each individual predictor uses the final epoch 50 after fitting 798 Smooth rows. The table below gives the arithmetic mean and sample SD over three initialization and shuffle seeds. It uses one validation population.",
        table(
            ["Capacity", "Encoded field RMSE", "Domain drop MAE", "Material drop MAE"],
            aggregates,
        ),
        "## Members and ensembles",
        "Domain bands use x=0…11 and 308…319. Material planes use x=32 and 287. Each tap uses fluid-fraction weights and the upstream-minus-downstream sign. Gauge relative L2 uses density relative to one. The correlation and worst-ten overlap compare per-row encoded RMSE with absolute domain drop error. Inference state MiB excludes optimizer state.",
        table(
            [
                "Capacity",
                "Member",
                "Encoded RMSE",
                "Gauge rel. L2",
                "Domain MAE",
                "Material MAE",
                "Field/drop ρ",
                "Worst-ten overlap",
                "State MiB",
            ],
            t,
        ),
        "Each ensemble row scores the arithmetic mean in the indicated space. Member fields are decoded before averaging density. The local ensemble HDF5 also contains the mean encoded field and its separate decoded result. The following are differences between the two orders, averaged over rows.",
        table(
            [
                "Capacity",
                "Absolute domain drop difference",
                "Density RMSE between orders",
            ],
            transformations,
        ),
        "![Per-geometry field and drop errors](figures/s4_field_drop.png)",
        table(
            [
                "Capacity",
                "Selection",
                "Released geometry",
                "Field rank",
                "Drop rank",
                "Field RMSE",
                "Absolute domain drop error",
            ],
            examples,
        ),
        "Ranks are within the same 100 Smooth development geometries, largest error first. Each pair of rows identifies cases one would prioritize under each loss.",
        "## Disagreement",
        "Each diagnostic uses three final members, population SD and frozen descending top-decile ranks. Field spread is spatial RMS of pointwise SD over all stored pixels. Drop spread is SD of the three member drops. Top-ten overlap has an expected value of one under independent random rankings. Positive correlation alone does not establish a safe deployment threshold.",
        table(["Capacity", "Score and error", "Spearman ρ", "Top overlap"], ranks),
        "## External geometry-only readouts",
        "Each entry summarizes predictions on slices of one documented parent, using the frozen source model and source bounds. These values describe the outputs under an assumed source-protocol use of the geometry. The Adam FVM values do not enter this table. Error and accuracy cannot be calculated without comparable references.",
        table(
            [
                "Member",
                "Parent",
                "Rows",
                "Domain min",
                "Domain median",
                "Domain max",
                "Material median",
                "Negative encoded pixels (%)",
            ],
            external,
        ),
        "For each pilot row the exported member table records the failed source-geometry gate, held solver status and absence of a reference. The three-member [pilot disagreement table](sprint4/pilot_disagreement.parquet) includes RMS encoded and gauge spread, domain drop SD and material drop SD. The [source bridge report](s4_solver_bridge.md) describes the recovery evidence.",
        "[Protocol](../research/sprint4_protocol.md) · [Index and checkpoint manifests](sprint4_index.json) · [Row-level measurements](sprint4)",
    ]
    (REPORT / "sprint4_results.md").write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    from s4_summary import main as summarize_sprint

    main()
    summarize_sprint()
