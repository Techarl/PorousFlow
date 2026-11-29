"""Verify portable Phase 1 snapshots and render the channel and mass-drift checks."""

import json

import matplotlib.pyplot as plt
import numpy as np
from s5b_run import CFG, ROOT, measure, sha


def main():
    directory = ROOT / "reports/s5b_v1"
    ledger = json.loads((directory / "run.json").read_bytes())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for case, result in ledger["cases"].items():
        folder = directory / case
        snapshot = folder / "snapshot.npz"
        history = folder / "history.jsonl"
        assert (
            sha(snapshot) == result["fields_sha256"]
            and sha(history) == result["history_sha256"]
        )
        rows = [json.loads(line) for line in history.read_text().splitlines()]
        steps = [r["step"] for r in rows]
        assert steps == list(range(0, result["step"] + 1, CFG["window"]))
        with np.load(snapshot) as data:
            rho, u, solid = data["rho"], data["velocity"], data["solid"]
            assert int(data["step"]) == steps[-1]
            np.testing.assert_array_equal(data["pressure"], (rho - 1) / 3)
            metrics, p, q = measure(rho, u, solid, case)
            np.testing.assert_array_equal(q, data["mass_flux_x"])
            np.testing.assert_array_equal(p, data["pressure_x"])
            for key, value in metrics.items():
                np.testing.assert_allclose(value, result["last"][key], rtol=1e-12)
            L, H = solid.shape
            if case.startswith("A"):
                eta = (np.arange(H) + 0.5) / H
                ux = u[L // 2, :, 0]
                axes[0].plot(eta, ux / ux.mean(), "o", ms=3, label=case)
                a, b = L // 4, 3 * L // 4
                x = np.arange(a, b + 1)
                model_drop = 12 * CFG["solver"]["nu"] * ux.mean() * (b - a) / H**2
                axes[1].plot((x - a) / (b - a), (p[x] - p[b]) / model_drop, label=case)
            else:
                axes[2].semilogy(
                    np.asarray(steps[1:]) / 1000,
                    [r["mass_drift"] for r in rows[1:]],
                    label="Obstructed",
                )
    eta = np.linspace(0, 1)
    axes[0].plot(eta, 6 * eta * (1 - eta), "k--", label="Analytical")
    axes[1].plot([0, 1], [1, 0], "k--", label="Analytical")
    axes[2].axhline(
        CFG["gates"]["mass_drift"], ls="--", color="k", label="Acceptance limit"
    )
    for ax, title, xlabel, ylabel in zip(
        axes,
        ["Midpoint velocity", "Central pressure line", "Fluid mass drift"],
        ["y/H", "Fraction of tap spacing", "Lattice steps (thousands)"],
        [
            "u / section mean",
            "Gauge difference / analytical drop",
            "Relative change per 1,000 steps",
        ],
        strict=True,
    ):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(fontsize=8)
    fig.savefig(ROOT / "reports/figures/s5b_controls.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
