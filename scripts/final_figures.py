"""Rebuild the technical-presentation figures from archived evaluation results."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

REPORT = Path(__file__).resolve().parents[1] / "reports"
OUT = REPORT / "final_presentation/figures"
TAB = REPORT / "dual_b_models/final_stb"
TEAL, ORANGE, INK = "#126662", "#ad5431", "#172f41"
MODELS = [
    ("porosity_ridge", "Porosity Ridge"),
    ("geometry_ridge", "Five-feature Ridge"),
    ("lightgbm", "LightGBM"),
]


def page(title, subtitle, height=7):
    fig = plt.figure(figsize=(12.8, height), facecolor="white")
    fig.text(0.065, 0.946, title, fontsize=23, fontweight="bold", color=INK)
    fig.text(0.065, 0.893, subtitle, fontsize=13, color="#425969")
    return fig


def finish(fig, name, note):
    fig.text(0.065, 0.036, note, fontsize=10.7, color="#425969")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(OUT / f"{name}.{ext}", dpi=190, facecolor="white", metadata=meta)
    plt.close(fig)


def pressure(summary, matched):
    df = pd.read_csv(summary)
    ref = "smooth_matched" if matched else "smooth_fill"
    protocol = "Matched starting weights" if matched else "Original training protocol"
    fig = page(
        "Adding Rough geometries to FNO training",
        protocol
        + "  ·  100 Smooth and 57 Rough validation geometries  ·  1,640 updates per fit",
    )
    grid = fig.add_gridspec(
        2, 2, left=0.12, right=0.94, bottom=0.20, top=0.77, hspace=0.55, wspace=0.32
    )
    colors = [TEAL, ORANGE, "#635391"]
    for col, domain in enumerate(["smooth", "rough"]):
        part = df[df.domain.str.lower().eq(domain)]
        for i, metric in enumerate(["fluid_rmse_mean", "drop_abs_error_mean"]):
            ax = fig.add_subplot(grid[i, col])
            wide = part.pivot(index="seed", columns="model", values=metric)[
                [ref, "combined_fill"]
            ]
            assert list(wide.index) == [42, 43, 44]
            for (seed, vals), color in zip(wide.iterrows(), colors):
                ax.plot(
                    [0, 1],
                    1000 * vals.to_numpy(),
                    "o-",
                    color=color,
                    lw=2.4,
                    ms=7,
                    label=str(seed),
                )
            ax.set(
                xlim=(-0.18, 1.18),
                xticks=[0, 1],
                xticklabels=["Smooth only", "Smooth + Rough"],
                ylabel=("Fluid RMSE" if i == 0 else "Pressure-drop MAE") + "  (×10⁻³)",
            )
            ax.set_ylim(0, 1.12 * 1000 * wide.to_numpy().max())
            ax.grid(axis="y", color="#e4e9eb")
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(
                    domain.title() + " validation",
                    loc="left",
                    color=INK,
                    fontweight="bold",
                )
            if i == 0 and col == 0:
                handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        ["Seed " + s for s in labels],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.073),
        ncol=3,
        frameon=False,
    )
    finish(
        fig,
        "pressure_matched_initialization" if matched else "pressure_three_seeds",
        "Mean case-level errors in lattice gauge pressure. Each line pairs two fits with the same seed.",
    )


def panel_metrics():
    df = pd.read_csv(REPORT / "final_b/cohort_metrics.csv").set_index(
        ["model", "cohort"]
    )
    names = [
        (model + "_" + target, title + "   ·   " + scale)
        for target, scale in [("raw", "K"), ("log", "ln K")]
        for model, title in MODELS
    ]
    names += [
        ("small_cnn_raw", "Small CNN   ·   K"),
        ("resnet18_raw", "ResNet18   ·   K"),
        ("vgg19_control_raw", "VGG19 control   ·   K"),
    ]
    return [
        (
            title,
            [
                df.at[(model, cohort), "mape_pct"]
                for cohort in ["internal", "foam_unseen", "carbon_unseen"]
            ],
        )
        for model, title in names
    ]


def permeability():
    rows = panel_metrics()
    fig = page(
        "Permeability error changes with the evaluation source",
        "Mean absolute percentage error against publisher-reported K  ·  lower is better",
    )
    ax = fig.add_axes([0.30, 0.145, 0.62, 0.595])
    values = np.array([v for _, v in rows])
    image = ax.imshow(
        values, aspect="auto", cmap="YlGnBu", norm=LogNorm(vmin=6, vmax=1600)
    )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12)
    ax.set_xticks(
        range(3),
        [
            "Synthetic · Tier 2\n675 images",
            "Foam · Tier 2\n392 slices",
            "Carbon · Tier 3\n292 slices",
        ],
        fontsize=13,
    )
    ax.xaxis.set_ticks_position("top")
    ax.tick_params(length=0, pad=8)
    for i, vals in enumerate(values):
        for j, value in enumerate(vals):
            color = "white" if image.norm(value) > 0.60 else INK
            ax.text(
                j,
                i,
                f"{value:,.1f}%",
                color=color,
                ha="center",
                va="center",
                fontsize=13,
            )
    for edge in [2.5, 5.5]:
        ax.axhline(edge, color="white", lw=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(
        fig,
        "permeability_models",
        "One parent per external column. Eight prior slices per parent are reported separately. Carbon exceeds the continuity residual tolerance.",
    )


def permeability_errors():
    fig = page(
        "Low permeability and unseen generator families",
        "LightGBM  ·  grouped synthetic holdout  ·  Tier 2 publisher-reported K",
        height=6.6,
    )
    grid = fig.add_gridspec(
        1, 2, left=0.085, right=0.965, top=0.74, bottom=0.23, wspace=0.34
    )
    ax = fig.add_subplot(grid[0, 0])
    table = pd.read_csv(REPORT / "final_b/internal_family_k_decade.csv")
    for label, model, color in [
        ("K", "lightgbm_raw", ORANGE),
        ("ln K", "lightgbm_log", TEAL),
    ]:
        stats = (
            table[table.model.eq(model) & table.family.eq("all") & table.n.gt(0)]
            .set_index("k_exponent")
            .sort_index()
        )
        assert stats.n.sum() == 675
        ax.plot(
            stats.index, stats.mape_pct, "o-", lw=2.5, ms=7, label=label, color=color
        )
    ax.set_xticks(stats.index, [f"$10^{{{n}}}$\n({s})" for n, s in stats.n.items()])
    ax.set_xlabel("Lower edge of K decade  (images)")
    ax.set_ylabel("MAPE (%)")
    ax.set_yscale("log")
    ax.set_title("Error by K magnitude", loc="left", fontweight="bold")
    ax.legend(frameon=False, title="Training target", loc="upper right")
    ax = fig.add_subplot(grid[0, 1])
    df = pd.read_csv(TAB / "log_target/metrics.csv").query(
        "model == 'lightgbm' and split == 'internal'"
    )
    labels = ["QSGS", "RSPM", "Voronoi"]
    within = df.query("level == 'family' and experiment == 'group_holdout'").set_index(
        "stratum"
    )
    excluded = df.query("level == 'all'").set_index("experiment")
    ids = np.arange(len(labels))
    ax.bar(
        ids - 0.18,
        within.loc[labels, "mape_pct"],
        0.35,
        label="Family in training",
        color=TEAL,
    )
    ax.bar(
        ids + 0.18,
        excluded.loc[["unseen_" + x for x in labels], "mape_pct"],
        0.35,
        label="Family held out",
        color=ORANGE,
    )
    ax.set(
        xticks=ids,
        xticklabels=labels,
        ylabel="MAPE (%)",
        xlabel="225 internal test images per family",
    )
    ax.set_title("Transfer with ln K target", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=11)
    for ax in fig.axes:
        ax.grid(axis="y", color="#e4e9eb")
        ax.set_axisbelow(True)
    finish(
        fig,
        "permeability_transfer",
        "K decades span a factor of ten. Each transfer comparison uses the same held-out images and disjoint release ordinals.",
    )


def field_example(source, upstream):
    import h5py
    import torch
    from dual_a_cpu import pressure as lattice_pressure
    from dual_a_deep_train import REV, digest, make_model, revision

    if revision(upstream) != REV:
        raise ValueError("The upstream FNO source differs from the training revision")
    sys.path.insert(0, str(upstream / "permFNO"))
    torch.set_num_threads(1)
    archive = REPORT / "dual_a_deep/combined"
    path = source / "rough_validation_2D.h5"
    if (
        digest(path)
        != json.loads((archive / "inputs.json").read_bytes())["sources"][path.name]
    ):
        raise ValueError("Official Rough HDF5 identity changed")
    with h5py.File(path) as data:
        idx = len(data["name"]) // 2
        fill = data["input/fill"][idx, 0]
        reference = lattice_pressure(data["output/p"][idx, 0], data["bounds"][:])
    inputs = torch.tensor(np.stack([fill, np.zeros_like(fill)]))[None]
    images = [fill, reference]
    captions = ["Solid fill fraction", "LBM reference"]
    for model_name, label in [
        ("smooth_fill", "Smooth-only FNO"),
        ("combined_fill", "Combined FNO"),
    ]:
        state = torch.load(
            archive / (model_name + ".pt"), map_location="cpu", weights_only=True
        )
        model = make_model(state["kind"]).eval()
        model.load_state_dict(state["model"])
        with torch.inference_mode():
            pred = model(inputs)[0, 0].numpy() * state["scale"]
        rmse = np.sqrt(np.sum((1 - fill) * (pred - reference) ** 2) / np.sum(1 - fill))
        original = (
            pd.read_csv(archive / (model_name + ".csv"))
            .query("domain == 'rough' and row == @idx")
            .iloc[0]
        )
        if not np.isclose(rmse, original.fluid_rmse, atol=1e-7, rtol=1e-3):
            raise ValueError("Example case differs from recorded GPU metrics")
        images.append(pred)
        captions.append(f"{label}  ·  RMSE {rmse:.5f}")
    lo = min(a[fill < 1].min() for a in images[1:])
    hi = max(a[fill < 1].max() for a in images[1:])
    fig = page(
        "A pressure-field prediction on a Rough geometry",
        f"Official Rough validation  ·  middle file row {idx} (zero-based)  ·  seed 42",
    )
    grid = fig.add_gridspec(
        2, 2, left=0.065, right=0.90, bottom=0.12, top=0.78, hspace=0.33, wspace=0.12
    )
    for i, (a, title) in enumerate(zip(images, captions)):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        if i:
            im = ax.imshow(
                np.ma.masked_where(fill >= 1, a).T,
                origin="lower",
                vmin=lo,
                vmax=hi,
                cmap="viridis",
            )
        else:
            ax.imshow(a.T, origin="lower", vmin=0, vmax=1, cmap="Greys")
        ax.set(xticks=[], yticks=[], facecolor="#d7d9d7", title=title)
    cax = fig.add_axes([0.905, 0.20, 0.014, 0.50])
    fig.colorbar(im, cax=cax, label="Lattice gauge pressure")
    finish(
        fig,
        "pressure_example",
        "Flow runs left to right. Gray in pressure panels marks solid cells. All three pressure panels share one color scale.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pressure-summary", type=Path, default=REPORT / "final_a/seed_metrics.csv"
    )
    parser.add_argument(
        "--matched-summary",
        type=Path,
        default=REPORT / "final_a/init_matched_seed_metrics.csv",
    )
    parser.add_argument("--example-data", type=Path)
    parser.add_argument(
        "--upstream", type=Path, default=REPORT.parent.parent / "upstream"
    )
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
        }
    )
    permeability()
    permeability_errors()
    pressure(args.pressure_summary, matched=False)
    pressure(args.matched_summary, matched=True)
    if args.example_data:
        field_example(args.example_data, args.upstream)
