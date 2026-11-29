"""Plot ordinary relative error, baseline ability and absolute primary contrasts on new groups."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from g7_native_data import ROOT


def main():
    directory = ROOT / "reports/g7_results/native"
    folder = directory / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    members = pd.read_csv(directory / "absolute_and_relative.csv")
    effects = pd.read_csv(directory / "paired_effects.csv")
    pops = ["test_id", "test_family", "test_porosity", "test_topology"]
    labels = ["Seen families", "Voronoi", "High porosity", "Coarse-severed"]
    models = {
        "geometry_log_ridge_profile": ("Geometry ridge", "#151d31"),
        "fill_drop": ("Fill, core + drop", "#2a71a6"),
        "sdf_drop": ("SDF, core + drop", "#aa510e"),
        "fill_mixed": ("Fill, balanced", "#16806d"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
    for ax, metric, title in zip(
        axes[0],
        ["core_rel", "drop_rel"],
        ["Core relative L2", "Relative pressure-drop error"],
        strict=True,
    ):
        x = np.arange(len(pops))
        for j, (key, (label, color)) in enumerate(models.items()):
            vals = members[members.model == key].set_index("split").reindex(pops)
            ax.scatter(
                x + (j - 1.5) * 0.105,
                vals[metric],
                color=color,
                marker=["D", "o", "s", "^"][j],
                label=label,
                s=37,
            )
        zeros = members[members.model == "zero"].set_index("split").reindex(pops)
        ax.plot(
            x,
            zeros[metric],
            color="#787878",
            linestyle="--",
            linewidth=0.95,
            label="Zero-field reference",
        )
        ax.set_yscale("log")
        ax.set_xticks(x, labels, rotation=10)
        ax.set_ylabel(title + " (log scale)")
        ax.grid(axis="y", alpha=0.22)
    axes[0, 0].legend(fontsize=8, loc="best")
    for ax, metric, label in zip(
        axes[1],
        ["core_rmse", "drop_abs"],
        ["Core RMSE", "Pressure-drop MAE"],
        strict=True,
    ):
        for j, (contrast, color) in enumerate(
            (
                ("SDF at core plus drop", "#aa510e"),
                ("Amplitude balance at core plus drop", "#16806d"),
            )
        ):
            e = (
                effects[(effects.comparison == contrast) & (effects.metric == metric)]
                .set_index("population")
                .reindex(pops)
            )
            y = np.arange(len(pops)) + (j - 0.5) * 0.19
            delta = 100 * e.delta / e.baseline
            lo = 100 * e.low95 / e.baseline
            hi = 100 * e.high95 / e.baseline
            ax.hlines(y, lo, hi, color=color)
            ax.scatter(delta, y, s=24, color=color, marker=["s", "^"][j])
        ax.axvline(0, color="#777777", linestyle="--", lw=0.9)
        ax.set_yticks(np.arange(len(pops)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"Change in {label} (% of fill/core + drop)")
        ax.grid(axis="x", alpha=0.22)
    fig.supxlabel(
        "Lower panels show 95% intervals for paired absolute-error differences, scaled by each population’s observed mean base error.",
        fontsize=9,
    )
    fig.savefig(folder / "native_primary.png", dpi=170)
    plt.close(fig)
    print(folder / "native_primary.png")


if __name__ == "__main__":
    main()
