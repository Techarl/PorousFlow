"""Plot the registered mesh comparison from the sealed final reference receipt."""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from g7_reference_queue import ROOT, read


def worst(change):
    return 100 * max(
        abs(change["R_relative_change"]), change["common_core_relative_L2"]
    )


def main():
    if not (ROOT / "reports/g7_confirmation_lock.json").exists():
        raise ValueError("Confirmation lock required")
    rows = read(ROOT / "reports/g7_reference_refined_all_expanded_adaptive.json")[
        "rows"
    ]
    strata = defaultdict(list)
    matched = defaultdict(list)
    for r in rows:
        c = r["changes"]["2_to_4"]
        if c["both_pass_physics"]:
            strata[r["split"]].append(worst(c))
        d = r["changes"].get("4_to_8")
        if d:
            matched[d["both_pass_physics"]].append((worst(c), worst(d)))
    names = {
        "train": "Training",
        "dev": "Development",
        "test_id": "ID test",
        "test_family": "Voronoi",
        "test_porosity": "High porosity",
        "real_dev": "Material development",
        "test_topology": "Coarsened path lost",
    }
    order = sorted(
        strata, key=lambda s: (list(names).index(s) if s in names else len(names), s)
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    colors = ["#315e72" if s in ("train", "dev") else "#749d9e" for s in order]
    ns = [len(strata[s]) for s in order]
    hits = [int(np.count_nonzero(np.array(strata[s]) > 5)) for s in order]
    fractions = [100 * k / n for k, n in zip(hits, ns)]
    bars = ax.barh(np.arange(len(order)), fractions, color=colors)
    ax.bar_label(bars, labels=[f"{k}/{n}" for k, n in zip(hits, ns)], padding=3)
    ax.set_yticks(
        np.arange(len(order)), [names.get(s, s.replace("_", " ")) for s in order]
    )
    ax.invert_yaxis()
    ax.set_xlim(0, min(112, max(65, max(fractions) + 18)))
    ax.set_xlabel("Paired physics passes exceeding 5% (%)")
    ax.set_title("Native x2 to x4", loc="left", fontweight="bold")
    for passed, data in matched.items():
        a = np.asarray(data)
        bx.scatter(
            a[:, 0],
            a[:, 1],
            s=26,
            alpha=0.75,
            marker="o" if passed else "x",
            color="#397b7b" if passed else "#ad5234",
            label="Both pass physics" if passed else "Physical gate changed or failed",
        )
    if not matched:
        raise ValueError("No adaptive pairs")
    top = max(max(max(pair) for pair in a) for a in matched.values()) * 1.12
    bx.plot([0, top], [0, top], ls=":", color="#7a7a7a", lw=1)
    bx.axhline(5, ls="--", color="#a54030", lw=1)
    bx.set(
        xlim=(0, top),
        ylim=(0, top),
        xlabel="x2 to x4 discrepancy (%)",
        ylabel="x4 to x8 discrepancy (%)",
    )
    bx.set_title("Geometry-matched x8 follow-up", loc="left", fontweight="bold")
    bx.legend(frameon=False, fontsize=8)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    figure = ROOT / "reports/g7_reference/native_population_mesh.png"
    fig.savefig(figure, dpi=175)
    plt.close(fig)
    print(figure.relative_to(ROOT))


if __name__ == "__main__":
    main()
