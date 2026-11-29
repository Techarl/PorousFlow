"""Verify both Smooth splits and compare the released targets on duplicate input masks."""

import hashlib
import json
from collections import defaultdict

import h5py
import matplotlib
import numpy as np
from s4_protocol import ROOT, SOURCE_TRANSFORM, decode_density, field_observables

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def differences(a):
    return {
        "cells": a.size,
        "mean": float(a.mean()),
        "rmse": float(np.sqrt(np.mean(a**2))),
        "minimum": float(a.min()),
        "maximum": float(a.max()),
        "max_abs": float(abs(a).max()),
        "abs_p50_p90_p99": np.quantile(abs(a), [0.5, 0.9, 0.99]).tolist(),
    }


def scan():
    inventory = json.loads((ROOT / "data/metadata/mendeley-v2.json").read_bytes())
    sources, groups = [], defaultdict(list)
    for split in ("train", "validation"):
        name = f"smooth_{split}_2D.h5"
        record = next(r for r in inventory if r["filename"] == name)
        path = ROOT / "data/raw" / name
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Source hash mismatch for {name}")
        with h5py.File(path, "r") as f:
            count = len(f["name"])
            datasets = {}

            def inspect(key, obj, datasets=datasets):
                if isinstance(obj, h5py.Dataset):
                    datasets[key] = {
                        "shape": list(obj.shape),
                        "dtype": str(obj.dtype),
                        "attr_keys": list(obj.attrs),
                    }

            f.visititems(inspect)
            sources.append(
                {
                    "split": split,
                    "filename": name,
                    "sha256": digest,
                    "bounds": f["bounds"][:].tolist(),
                    "rows": count,
                    "root_attribute_keys": list(f.attrs),
                    "datasets": datasets,
                }
            )
            core_fractions = {}
            for i, raw_name in enumerate(f["name"]):
                fill = f["input/fill"][i, 0]
                key = array_sha(fill)
                core_fractions[key] = float(1 - fill[32:288].mean(dtype=np.float64))
                groups[key].append(
                    {
                        "split": split,
                        "row": i,
                        "filename": name,
                        "vti_name": raw_name.decode(),
                    }
                )
            sources[-1]["unique_geometry_core_fluid_fraction"] = {
                "count": len(core_fractions),
                "region_x_half_open": [32, 288],
                "quantiles": [0, 0.1, 0.5, 0.9, 1],
                "values": np.quantile(
                    list(core_fractions.values()), [0, 0.1, 0.5, 0.9, 1]
                ).tolist(),
            }
    return sources, {key: rows for key, rows in groups.items() if len(rows) > 1}


def compare_pair(key, rows, figure_name=None):
    labels, densities, observations = [], [], []
    for row in rows:
        with h5py.File(ROOT / "data/raw" / row["filename"], "r") as f:
            i = row["row"]
            fill, raw = f["input/fill"][i, 0], f["output/p"][i, 0]
            if array_sha(fill) != key:
                raise ValueError("Geometry bytes changed")
            encoded = raw.astype(np.float64)
            density = decode_density(encoded, f["bounds"][:], SOURCE_TRANSFORM)
            labels.append(encoded)
            densities.append(density)
            observations.append(
                dict(
                    **row,
                    encoded_row_sha256=array_sha(raw),
                    encoded_range=[float(encoded.min()), float(encoded.max())],
                    **field_observables(density, fill),
                )
            )
    z = labels[1] - labels[0]
    rho = densities[1] - densities[0]
    x = np.arange(fill.shape[0])[:, None]
    core = np.broadcast_to((x >= 32) & (x < 288), fill.shape)
    regions = {
        "whole": np.ones_like(fill, dtype=bool),
        "buffers": ~core,
        "core_open_fill_eq_0": core & (fill == 0),
        "core_solid_fill_eq_1": core & (fill == 1),
        "core_mixed_fill": core & (fill > 0) & (fill < 1),
    }
    stats = {
        k: {
            "encoded": differences(z[m]),
            "density_lattice": differences(rho[m]),
            "gauge_pressure_lattice": differences(rho[m] / 3),
        }
        for k, m in regions.items()
        if m.any()
    }
    a, b = observations
    drops = {
        k: b[k] - a[k]
        for k in ("pressure_drop_lattice", "material_pressure_drop_lattice")
    }
    output = {
        "geometry_sha256": key,
        "labels": observations,
        "signed_difference": f"row {b['row']} minus row {a['row']}",
        "regional_differences": stats,
        "drop_differences": drops,
        "max_abs_encoded_location_xy": [
            int(v) for v in np.unravel_index(abs(z).argmax(), z.shape)
        ],
        "pair_minimum_deterministic_encoded_rmse": stats["whole"]["encoded"]["rmse"]
        / 2,
    }
    if figure_name is None:
        return output
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 8.4), constrained_layout=True)
    vmin, vmax = min(a.min() for a in labels), max(a.max() for a in labels)
    for ax, field, title in zip(axes[:2], labels, [row["vti_name"] for row in rows]):
        surface = ax.imshow(
            field.T, origin="lower", vmin=vmin, vmax=vmax, cmap="viridis"
        )
        ax.set_title(title)
        fig.colorbar(surface, ax=ax, label="Encoded density")
    extent = abs(z).max()
    surface = axes[2].imshow(
        z.T, origin="lower", vmin=-extent, vmax=extent, cmap="RdBu_r"
    )
    axes[2].set_title("Signed difference (552 minus 445)")
    fig.colorbar(surface, ax=axes[2], label="Encoded density difference")
    for ax in axes:
        ax.set_ylabel("Stored y (px)")
        ax.set_xlabel("Stored x (px)")
    fig.savefig(ROOT / "reports/figures" / figure_name, dpi=160)
    plt.close(fig)
    return output


if __name__ == "__main__":
    sources, duplicates = scan()
    key, pair = next(
        (k, v)
        for k, v in duplicates.items()
        if any(r["vti_name"] == "2D_porous_188_00356032.vti" for r in v)
    )
    if [(r["split"], r["row"]) for r in pair] != [("train", 445), ("train", 552)]:
        raise ValueError("Unexpected ID 188 group in pinned release")
    splits = []
    for path in sorted((ROOT / "data/metadata").glob("smooth_group_split*.json")):
        spec = json.loads(path.read_bytes())
        positions = {}
        for group_key, records in duplicates.items():
            positions[group_key] = [
                "train"
                if r["row"] in spec["train_rows"]
                else "heldout"
                if r["row"] in spec["heldout_rows"]
                else "absent"
                for r in records
                if r["split"] == "train"
            ]
        splits.append(
            {"seed": spec["seed"], "path": path.name, "duplicates": positions}
        )
    output = {
        "scope": "All Smooth training and official validation HDF5 rows; exact float32 fill bytes",
        "source_transform": SOURCE_TRANSFORM,
        "sources": sources,
        "duplicate_groups": duplicates,
        "split_checks": splits,
        "id188": compare_pair(key, pair, "smooth_duplicate_188.png"),
        "other_pairs": [compare_pair(k, v) for k, v in duplicates.items() if k != key],
    }
    (ROOT / "reports/smooth_duplicate_labels.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
