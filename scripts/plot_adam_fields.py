"""Show one native PUV map from each pilot parent using the frozen release order."""

import json

import matplotlib
import numpy as np
from audit_adam_fvm import INDEX, ROOT, grid, local, numeric_csv
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    samples = json.loads(INDEX.read_bytes())["samples"]
    representatives = {}
    for row in samples:
        representatives.setdefault(row["parent_id"], row)
    fig, axes = plt.subplots(
        len(representatives), 2, figsize=(9, 7.5), constrained_layout=True
    )
    for row, panels in zip(representatives.values(), axes):
        with Image.open(local(row["geometry"])) as img:
            solid = np.asarray(img.convert("L")) >= 150
        p, u, v = grid(numeric_csv(local(row["puv"]), "P,U,V,x,y"), solid.shape)
        pore = ~solid
        inlet, outlet = (np.mean(p[:, j][pore[:, j]]) for j in (0, -1))
        pressure = (p - outlet) / (inlet - outlet)
        speed = np.hypot(u, v)
        relative_speed = speed / speed[pore].mean()
        for ax, field, title, cmap in zip(
            panels,
            [pressure, relative_speed],
            ["Port-scaled pressure", "Speed / mean pore speed"],
            ["viridis", "magma"],
        ):
            cmap = plt.get_cmap(cmap).copy()
            cmap.set_bad("#cccccc")
            im = ax.imshow(
                np.ma.array(field, mask=solid),
                origin="upper",
                cmap=cmap,
                interpolation="nearest",
            )
            fig.colorbar(im, ax=ax, shrink=0.75)
            ax.set_title(title)
            ax.set_xlabel("Native column (flow →)")
            ax.set_ylabel("Native row (downward)")
        panels[0].text(
            0.01,
            1.14,
            row["sample_id"],
            transform=panels[0].transAxes,
            weight="bold",
            fontsize=11,
        )
    fig.savefig(ROOT / "reports/figures/adam_native_fields.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
