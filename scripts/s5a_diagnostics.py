"""Locate negative raw predictions in the frozen external development pilot."""

import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from s4_infer import sha
from s4_protocol import decode_density
from scipy.ndimage import binary_dilation
from smoke import ROOT


def regions(fill):
    """Partition the registered Adam grid, using four-neighbor interface adjacency."""
    if fill.shape != (320, 256) or not np.isin(fill, [0, 1]).all():
        raise ValueError("Expected binary projected Adam geometry [320,256]")
    solid = fill.astype(bool)
    buffer = np.ones_like(solid)
    buffer[32:288] = False
    near = binary_dilation(solid) & ~solid & ~buffer
    return {
        "buffer": buffer,
        "core_solid": solid & ~buffer,
        "core_adjacent_pore": near,
        "core_other_pore": ~buffer & ~solid & ~near,
    }


def range_figure(fill, raw, model):
    density = decode_density(raw, model["source_bounds"], model["target_transform_id"])
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.5), layout="constrained")
    for ax, field, label, cmap, limits in zip(
        axes.flat,
        [fill, raw, raw < 0, density],
        [
            "Solid fraction",
            "Raw encoded density",
            "Negative mask (1 = negative)",
            "Decoded lattice density",
        ],
        ["Greys", "viridis", "Reds", "viridis"],
        [(0, 1), (None, None), (0, 1), (None, None)],
        strict=True,
    ):
        im = ax.imshow(
            field.T,
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set(title=label, xlabel="x (stored pixels)", ylabel="y")
        for face in [31.5, 287.5]:
            ax.axvline(face, color="0.5", lw=0.7, ls="--")
        fig.colorbar(im, ax=ax, shrink=0.75)
    return fig


def main():
    def read(path):
        return json.loads((ROOT / path).read_bytes())

    index = read("reports/sprint4_index.json")
    ds = read(index["pilot_dataset"])
    source = ROOT / ds["h5_path"]
    if sha(source) != ds["sha256"]:
        raise ValueError("Pilot input checksum mismatch")
    rows = pd.read_parquet(ROOT / index["pilot_predictions"])
    results = []
    with h5py.File(source) as data:
        for member, subset in rows.groupby("model"):
            model = read("data/metadata/s4_models/" + member + ".json")
            exp = read("reports/sprint4/adam_pilot_dataset-" + member + ".json")
            path = (
                ROOT
                / index["exports"]["adam_pilot_dataset/" + member]
                / "predictions.h5"
            )
            if (
                sha(path) != exp["sha256"]["predictions.h5"]
                or sha(ROOT / model["weights_path"]) != exp["weights_sha256"]
            ):
                raise ValueError("Archived model or prediction checksum mismatch")
            with h5py.File(path) as pred:
                examples = set(subset.groupby("parent_id").row.min())
                for row in subset.itertuples(index=False):
                    fill = data["input/fill"][row.row, 0]
                    z = pred["prediction"][row.row, 0]
                    if data["name"].asstr()[row.row] != row.name or not np.isclose(
                        (z < 0).mean(), row.pred_below_zero_fraction
                    ):
                        raise ValueError("Name or negative-fraction mismatch")
                    for region, mask in regions(fill).items():
                        results.append(
                            {
                                "model": member,
                                "parent": row.parent_id,
                                "row": row.row,
                                "name": row.name,
                                "region": region,
                                "pixels": int(mask.sum()),
                                "negative": int((mask & (z < 0)).sum()),
                            }
                        )
                    if member == "compact-42" and row.row in examples:
                        fig = range_figure(fill, z, model)
                        fig.suptitle(f"{member}  |  {row.name}")
                        fig.savefig(
                            ROOT / f"reports/figures/s5a_{row.parent_id}.png", dpi=140
                        )
                        plt.close(fig)
    pd.DataFrame(results).to_csv(ROOT / "reports/s5a_negative_regions.csv", index=False)


if __name__ == "__main__":
    main()
