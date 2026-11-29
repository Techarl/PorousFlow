"""Plot matched-slit fields, native section fluxes and the wall-location diagnostic."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matched_slit import A, B, DP, FLUID, H, HI, MU, N, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = compare(args.run)["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), layout="constrained")
    x = np.arange(N)
    rows = (np.arange(H) + HI) % N
    s = np.arange(H) + 0.5
    for kind, label, color in [("fvm", "Publisher FVM", "#b44c22"), ("lbm", "TRT LBM", "#14657f")]:
        with np.load(args.run / kind / "fields.npz") as state:
            p = state["p"][FLUID[:, 0]].mean(axis=0)
            axes[0].plot(x, (p - p[-1]) / DP, color=color, label=label)
            if kind == "fvm":
                qx, q = np.arange(N + 1) - .5, state["u_face"].sum(axis=0)
            else:
                qx, q = x, (np.where(FLUID, state["u"], 0) * state["rho"]).sum(axis=0)
            axes[1].plot(qx, q, ".-", color=color, markersize=3)
            g = results[kind]["metrics"]["delta_p"] / (B - A)
            axes[2].scatter(s, state["u"][rows, N // 2] / g, color=color, s=15, zorder=5)
    axes[0].plot(x, 1 - x/(N - 1), "--", color="0.35", label="Analytic", linewidth=1)
    for x_tap in (A, B):
        axes[0].axvline(x_tap, color="0.65", linestyle=":", linewidth=1)
    axes[0].set(title="Pore pressure", xlabel="x (cells), dotted lines = taps", ylabel="Outlet-referenced p / imposed Δp")
    axes[1].set(title="Section mass flux", xlabel="x (cells)", ylabel="Mass flow per unit depth (control units)")
    axes[2].plot(s, s * (H-s) / (2*MU), "--", color="0.25", label="Midlink walls")
    axes[2].plot(s, (s+.5) * (H+.5-s) / (2*MU), ":", color="0.25", label="Solid-center walls")
    axes[2].set(title="Midplane velocity", xlabel="Distance from midlink wall (cells)", ylabel="u / measured interior gradient")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
