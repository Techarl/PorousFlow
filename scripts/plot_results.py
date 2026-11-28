"""Render the measured validation curves, acquisitions and full-resolution fields."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from smoke import ROOT


def read(path):
    return json.loads(path.read_text())


def main(fno, unet, acquisition):
    target = ROOT / "reports/figures"
    target.mkdir(exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for name, path, color in [("FNO", fno, "#196582"), ("U-Net", unet, "#ac531e")]:
        hist = read(path / "history.json")
        left.plot([r["epoch"] for r in hist], [r["rmse"] for r in hist], label=name, color=color)
    left.set(
        xlabel="Epoch",
        ylabel="Encoded field RMSE",
        title="Official Smooth validation (100 fields)",
        yscale="log",
    )
    left.legend(frameon=False)
    results = read(acquisition / "result.json")["results"]
    for name, rows in results.items():
        right.plot(
            [len(r["rows"]) for r in rows],
            [r["scores"]["rmse"] for r in rows],
            marker="o",
            label=name.title(),
        )
    right.set(
        xlabel="Acquired geometry groups",
        ylabel="Encoded field RMSE",
        title="Offline acquisition (one pool seed)",
        xticks=[32, 64, 96],
    )
    right.legend(frameon=False)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(target / "smooth_validation.png", dpi=180)
    plt.close(fig)

    with np.load(fno / "validation_row0.npz") as a, np.load(unet / "validation_row0.npz") as b:
        assert np.array_equal(a["fill"], b["fill"]) and np.array_equal(a["target"], b["target"])
        fields = [
            a["fill"],
            a["target"],
            a["prediction"],
            b["prediction"],
            a["prediction"] - a["target"],
            b["prediction"] - b["target"],
        ]
    titles = ["Geometry fill", "Encoded target", "FNO", "U-Net", "FNO residual", "U-Net residual"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained")
    limit = max(abs(fields[4]).max(), abs(fields[5]).max())
    low = min(f.min() for f in fields[1:4])
    high = max(f.max() for f in fields[1:4])
    for i, (ax, field, title) in enumerate(zip(axes.flat, fields, titles)):
        limits = (0, 1) if i == 0 else ((low, high) if i < 4 else (-limit, limit))
        image = ax.imshow(
            field.T,
            origin="lower",
            vmin=limits[0],
            vmax=limits[1],
            cmap="coolwarm" if i >= 4 else "viridis",
        )
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, shrink=0.72)
    fig.suptitle("Official Smooth validation row 0, final checkpoints")
    fig.savefig(target / "smooth_fields.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fno", type=Path)
    parser.add_argument("unet", type=Path)
    parser.add_argument("acquisition", type=Path)
    args = parser.parse_args()
    main(args.fno, args.unet, args.acquisition)
