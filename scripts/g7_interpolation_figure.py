"""Render paired training-set field and drop errors for the eight-geometry control."""

import matplotlib

matplotlib.use("Agg")
import pandas as pd
from g7_interpolation import REPORT
from matplotlib import pyplot as plt


def main():
    data = pd.read_csv(REPORT / "per_case.csv")
    fig, axes = plt.subplots(
        2, 2, figsize=(8.8, 6), sharex=True, sharey="row", constrained_layout=True
    )
    for col, recipe in enumerate(("fill_drop", "fill_mixed")):
        g = data[data.recipe == recipe]
        for row, (key, label) in enumerate(
            (
                ("core_relative_l2", "Core relative L2"),
                ("drop_relative", "Relative drop error"),
            )
        ):
            ax = axes[row, col]
            pairs = g.pivot(
                index=["sample_id", "true_drop"], columns="fit", values=key
            ).reset_index()
            ax.vlines(
                pairs.true_drop,
                pairs.eight_terminal,
                pairs.formal_selected,
                color="#aaa",
                lw=1,
            )
            ax.scatter(
                pairs.true_drop,
                pairs.formal_selected,
                marker="o",
                facecolors="none",
                edgecolors="#34528b",
                label="Formal 111-geometry fit",
            )
            ax.scatter(
                pairs.true_drop,
                pairs.eight_terminal,
                marker="s",
                c="#ab4828",
                s=22,
                label="Eight-geometry terminal fit",
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.2)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(
                    "Absolute core + drop"
                    if col == 0
                    else "Amplitude-balanced core + drop"
                )
                ax.axhline(1.0, color="#555", ls=":", lw=1)
            else:
                ax.set_xlabel("Reference tap drop (fixture units)")
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.savefig(REPORT / "interpolation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
