"""Plot verified native iteration histories, truncated at each summary's executed count."""

import json

import matplotlib
import numpy as np
from audit_adam_fvm import (
    INDEX,
    RESULT,
    ROOT,
    local,
    numeric_csv,
    read_deck,
    summary_row,
)
from matplotlib.lines import Line2D

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    index = json.loads(INDEX.read_bytes())
    audited = {
        row["sample_id"]: row for row in json.loads(RESULT.read_bytes())["samples"]
    }
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6.8), constrained_layout=True, sharex="col", sharey="row"
    )
    for sample in index["samples"]:
        _, summary = summary_row(local(sample["summary"]), sample["stem"])
        n = int(summary["iter"])
        metrics = audited[sample["sample_id"]]["convergence"]
        trace = numeric_csv(local(sample["convergence"]), "iter,K,R,Kchange")[:n]
        if n != metrics["iterations"] or trace[-1, 2] != metrics["final_R"]:
            raise ValueError("Run the native audit before plotting")
        col = int(sample["input"] is not None)
        color = ("#22768b", "#9a546d")[col]
        ax, bx = axes[:, col]
        ax.plot(trace[:, 0], trace[:, 2], color=color, alpha=0.46, lw=0.85)
        ax.scatter(trace[-1, 0], trace[-1, 2], color=color, s=12, zorder=3)
        checks = np.arange(100, n, 100)
        delta = np.abs(1 - trace[checks - 100, 1] / trace[checks, 1])
        bx.plot(checks, delta, color=color, alpha=0.5, lw=0.85)
        bx.scatter(checks[-1], delta[-1], color=color, s=12)
        if col:
            residual_gate = float(read_deck(local(sample["input"]))["ResidualConv"])
    for col, name in enumerate(
        ("Aluminum foam · 8 slices", "Carbon electrode · 8 slices")
    ):
        ax, bx = axes[:, col]
        ax.set_title(name)
        ax.set_yscale("log")
        bx.set_yscale("symlog", linthresh=1e-4)
        bx.set_xlabel("Global iteration index (starts at 0)")
        for panel in (ax, bx):
            panel.grid(axis="y", alpha=0.23)
    axes[1, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Published continuity residual R")
    axes[1, 0].set_ylabel("100-step relative change in K")
    for ax, gate in zip(axes[:, 1], (residual_gate, 0.001)):
        ax.axhline(gate, color="#373737", lw=1, ls="--")
    axes[0, 1].legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color="#9a546d",
                label="Final active entry",
            ),
            Line2D(
                [],
                [],
                linestyle="--",
                color="#373737",
                label="Carbon stopping threshold",
            ),
        ],
        fontsize=8,
        loc="center right",
    )
    fig.savefig(ROOT / "reports/figures/adam_fvm_convergence.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
