"""Render one typical Rough pressure error and the synthetic K holdout predictions."""

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from dual_a_cpu import predict, pressure
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main(source):
    directory = ROOT / "reports"
    data = pd.read_csv(directory / "dual_a_cpu/scores.csv")
    subset = data.query(
        "fit == 'combined' and model == 'pod_ridge' and domain == 'rough'"
    )
    case = subset.iloc[np.argmin(abs(subset.fluid_rmse - subset.fluid_rmse.median()))]
    with h5py.File(source / case.file) as h5:
        fill = h5["input/fill"][case.row, 0]
        truth = pressure(h5["output/p"][case.row, 0], h5["bounds"][:])
    with np.load(directory / "dual_a_cpu/combined.npz") as model:
        estimate = predict(model, fill, "pod_ridge")
    fig = plt.figure(figsize=(12, 7), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35])
    fields = [truth, estimate]
    mask = fill >= 1
    lo = min(p[~mask].min() for p in fields)
    hi = max(p[~mask].max() for p in fields)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]

    def paint(ax, field, title, **kwargs):
        img = ax.imshow(
            np.ma.array(field, mask=mask).T,
            origin="lower",
            interpolation="nearest",
            **kwargs,
        )
        ax.set(xticks=[], yticks=[], title=title, facecolor="#d9d9d9")
        return img

    for ax, p, title in zip(
        axes, fields, ["Released LBM pressure", "POD + Ridge prediction"]
    ):
        img = paint(ax, p, title, vmin=lo, vmax=hi, cmap="viridis")
    fig.colorbar(
        img,
        ax=axes,
        orientation="horizontal",
        shrink=0.82,
        label="Lattice gauge pressure",
    )
    ax = fig.add_subplot(grid[1, 0])
    err = estimate - truth
    lim = np.max(np.abs(err[~mask]))
    img = paint(
        ax, err, "Prediction minus reference", cmap="RdBu_r", vmin=-lim, vmax=lim
    )
    fig.colorbar(img, ax=ax, orientation="horizontal", label="Lattice gauge pressure")
    ax = fig.add_subplot(grid[1, 1])
    summary = pd.read_csv(directory / "dual_a_cpu/summary.csv").query(
        "model == 'pod_ridge'"
    )
    for domain, color, offset in [
        ("smooth", "#2c718e", -0.19),
        ("rough", "#c16b43", 0.19),
    ]:
        vals = (
            summary[summary.domain.eq(domain)]
            .set_index("fit")
            .loc[["smooth", "rough", "combined"]]
        )
        ax.bar(
            np.arange(3) + offset,
            vals.fluid_rmse_mean,
            width=0.36,
            color=color,
            label=domain.title(),
        )
    ax.set(
        xticks=np.arange(3),
        xticklabels=["Smooth", "Rough", "Both"],
        xlabel="Training domain",
        ylabel="Mean fluid pressure RMSE",
        title="Official validation",
    )
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(grid[:, 2])
    b = pd.read_csv(directory / "dual_b_models/final_stb/log_target/predictions.csv.gz")
    holdout = b.query(
        "experiment == 'group_holdout' and model == 'lightgbm' and split == 'internal'"
    )
    for (family, group), color in zip(
        holdout.groupby("family"), ["#296c8d", "#bc6847", "#458467"]
    ):
        ax.scatter(
            group.published_k,
            group.predicted_k,
            s=12,
            alpha=0.55,
            color=color,
            label=family,
        )
    lim = [
        min(holdout.published_k.min(), holdout.predicted_k.min()) * 0.8,
        max(holdout.published_k.max(), holdout.predicted_k.max()) * 1.2,
    ]
    ax.plot(lim, lim, color="#303030", lw=1, linestyle="--")
    ax.set(
        xscale="log",
        yscale="log",
        xlim=lim,
        ylim=lim,
        xlabel="Published K",
        ylabel="Predicted K",
        title=f"LightGBM · {len(holdout)} synthetic holdout images",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False)
    fig.suptitle(
        f"Rough pressure field (median-error case, row {case.row}) and permeability holdout",
        fontsize=14,
    )
    fig.savefig(directory / "dual_task_results.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    main(parser.parse_args().data)
