"""Visualize the lost Voronoi passage and measured, fixed-shape mesh sensitivities."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.ndimage import label

from g7_reference_queue import CONTROLS, ROOT, read


def main():
    p = read(ROOT / "reports/g7_reference_qualification.json")
    geom = read(ROOT / "reports/g7_geometry_response.json")
    row = next(r for r in read(CONTROLS)["rows"] if r["family"] == "Voronoi")
    native = np.load(ROOT / row["mask_path"])
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(14, 3.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1, 1.35]},
    )
    for n, ax in zip((128, 64, 32), axes[:3]):
        b = 128 // n
        solid = native.reshape(n, b, n, b).mean((1, 3)) >= 0.5
        groups, _ = label(~solid)
        left = set(groups[0]) - {0}
        right = set(groups[-1]) - {0}
        display = np.where(solid, 0, np.where(np.isin(groups, list(left)), 2, 1))
        a = [
            rr
            for rr in geom["projection_comparison"]
            if rr["id"] == row["id"] and rr["projection"] == n
        ]
        if n == 128:
            res = "R / native = 1.00"
        elif left & right:
            res = f"R / native = {a[0]['R_projected_over_native']:.2f}"
        else:
            res = "No open through-path"
        ax.imshow(
            display.T,
            origin="lower",
            cmap=ListedColormap(["#2e3540", "#e1c9a5", "#55b4b0"]),
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        ax.set_title(f"{n} × {n} segmentation")
        ax.set_xlabel(res)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[-1]
    records = p["control_results"]
    y = np.arange(len(records))
    for change, color, name, mark in (
        ("1_to_2", "#b46d25", "128 → 256", "o"),
        ("2_to_4", "#087c84", "256 → 512", "s"),
    ):
        x = [
            100 * abs(v["fixed_shape"][change]["R_relative_change"])
            for v in records.values()
        ]
        ax.scatter(x, y, label=name, color=color, marker=mark, s=42)
    ax.axvline(5, color="gray", linestyle="--", linewidth=1.3)
    ax.set_yticks(y, ["QSGS", "RSPM", "Voronoi", "Foam", "Carbon"])
    ax.invert_yaxis()
    ax.set_xlabel("|Hydraulic resistance change| (%)")
    ax.set_title("Fixed native shape")
    ax.legend(
        frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 1.24), ncol=2
    )
    fig.suptitle(
        "Voronoi5/00121: teal pores connect to the inlet; dark cells are solid",
        x=0.35,
        fontsize=13,
    )
    dest = ROOT / "reports/g7_reference/native_geometry_and_mesh.png"
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
