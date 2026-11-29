"""Plot matched outlet and adjacent-grid discrepancies for the five prospective controls."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/g7_trt_model_controls"
COLORS = ("#227498", "#D27B2B", "#705490")
MARKERS = ("o", "s", "^")
FAMILY = {"aluminum_foam_CT": "Al foam", "carbon_electrode_reconstruction": "Carbon"}


def layers():
    control = json.loads((ROOT / "data/metadata/g7_controls.json").read_bytes())["rows"]
    ids = [c["id"] for c in control]
    labels = [FAMILY.get(c["family"], c["family"]) for c in control]
    refs = pd.read_csv(OUT / "references.csv")
    paired = pd.read_csv(OUT / "reference_pairs.csv")
    adjacent = pd.read_csv(OUT / "trt_adjacent_controls.csv")
    kinetic = set(refs[refs.source == "TRT"].H.dropna().astype(int))
    mac = set(refs[refs.source == "MAC"].H.dropna().astype(int))
    boundaries = {}
    for h in sorted(kinetic & mac):
        frame = (
            paired[(paired.MAC_H == h) & (paired.TRT_H == h)]
            .set_index("id")
            .reindex(ids)
        )
        fields = 100 * frame.reference_relative_l2_vs_TRT.to_numpy()
        resistance = 100 * frame.TRT_minus_MAC_R_over_TRT.abs().to_numpy()
        boundaries[f"H{h}"] = (fields, resistance)
    grids = {}
    for (_, h1, h2), rows in adjacent.groupby(
        ["requested_stage", "coarse_H", "fine_H"], sort=False, dropna=False
    ):
        frame = rows.set_index("id").reindex(ids)
        left = f"H{int(h1)}" if pd.notna(h1) else "Pending"
        right = f"H{int(h2)}" if pd.notna(h2) else "pending"
        grids[f"{left} → {right}"] = (
            100 * frame.core_relative_l2_vs_finer.to_numpy(),
            100 * frame.signed_R_change_over_finer.abs().to_numpy(),
        )
    return labels, boundaries, grids


def render():
    labels, closures, grids = layers()
    panels = [closures, grids]
    numbers = np.concatenate([x for panel in panels for v in panel.values() for x in v])
    top = max(10.0, np.ceil(np.nanmax(numbers) / 5) * 5)
    step = 5 if top <= 35 else 10 if top <= 75 else 20
    top = np.ceil(top / step) * step
    low = -0.13 * top
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.080, right=0.975, bottom=0.17, top=0.81, wspace=0.14, hspace=0.12
    )
    xs = np.arange(len(labels))
    for col, (values, title) in enumerate(
        zip(
            panels,
            ("MAC vs. TRT at equal height", "TRT between consecutive heights"),
            strict=True,
        )
    ):
        axes[0, col].set_title(
            title, loc="left", fontsize=13, fontweight="bold", pad=36
        )
        handles = []
        for i, (name, metrics) in enumerate(values.items()):
            offset = (i - 0.5 * (len(values) - 1)) * 0.19
            hits = int(np.isfinite(metrics[0]).sum())
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="",
                    marker=MARKERS[i],
                    markersize=6,
                    color=COLORS[i],
                    label=f"{name}  ({hits}/5)",
                )
            )
            for ir, metric in enumerate(metrics):
                ax = axes[ir, col]
                finite = np.isfinite(metric)
                ax.scatter(
                    xs[finite] + offset,
                    metric[finite],
                    color=COLORS[i],
                    marker=MARKERS[i],
                    s=45,
                    edgecolors="white",
                    linewidths=0.55,
                    zorder=3,
                )
                ax.scatter(
                    xs[~finite] + offset,
                    np.full((~finite).sum(), 0.56 * low),
                    color=COLORS[i],
                    marker="x",
                    s=29,
                    linewidths=1.4,
                    zorder=3,
                )
        axes[0, col].legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.015),
            ncol=min(3, len(values)),
            frameon=False,
            fontsize=8.4,
            handletextpad=0.35,
            columnspacing=0.9,
        )
        for row, axis in enumerate(axes[:, col]):
            axis.axhspan(low, 0, color="#f3f3f3", zorder=0)
            axis.axhline(0, color="#afb4b8", linewidth=0.8)
            axis.axhline(5, color="#474b4f", lw=1, ls=(0, (3, 3)), zorder=2)
            axis.set(
                ylim=(low, top * 1.06),
                xlim=(-0.5, len(labels) - 0.5),
                yticks=np.arange(0, top + step / 2, step),
            )
            axis.set_xticks(xs, labels)
            axis.tick_params(axis="both", length=0, labelsize=10, pad=4)
            axis.grid(axis="y", lw=0.6, color="#dde2e4")
            axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
            if col == 0:
                axis.set_ylabel(
                    (
                        "Core pressure L2 (%)",
                        "|ΔR| / R (%)",
                    )[row],
                    fontsize=10.5,
                )
    fig.text(
        0.08,
        0.958,
        "Numerical reference sensitivity on five native controls",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.088,
        "Percentages use same-height TRT on the left and finer TRT on the right. Pressure uses the common active core.",
        fontsize=10,
    )
    fig.text(
        0.08,
        0.051,
        "Dashed line = 5% reference criterion. Colored × = unavailable pair. Parentheses count valid controls out of five.",
        fontsize=10,
    )
    path = OUT / "reference_discrepancy.png"
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    render()
