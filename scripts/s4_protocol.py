"""Typed target transforms and stored-grid engineering readouts for Sprint 4."""

import json

import numpy as np
from smoke import ROOT

PROTOCOL = json.loads(
    (ROOT / "data/metadata/s4_readouts.json").read_text(encoding="utf-8-sig")
)
REGIONS = PROTOCOL["bands_half_open"]
SOURCE_TRANSFORM = "smooth-v2-sqrt-density"
SOURCE_BOUNDS = (0.0, 1.0, 0.5, 0.9999266266822815, 1.106823444366455)
SOURCE_BC = "D2Q9-TRT-u8e-5-rho1-noslip"
GRID = (320, 256)


def plane(array):
    a = np.asarray(array, dtype=np.float64)
    if a.shape == (1, *GRID):
        a = a[0]
    if a.shape != GRID or not np.isfinite(a).all():
        raise ValueError("Expected a finite [320,256] field ordered x,y")
    return a


def checked_bounds(bounds, transform_id):
    if transform_id not in (SOURCE_TRANSFORM, "publisher-sqrt-minmax-v1"):
        raise ValueError(f"Unsupported density transform {transform_id!r}")
    if bounds is None or len(bounds) != 5 or not np.isfinite(bounds).all():
        raise ValueError("Five finite transform bounds required")
    offset, scale, power, low, high = bounds
    if (offset, scale, power) != (0, 1, 0.5) or not low < high:
        raise ValueError("Expected min-max then square root")
    if transform_id == SOURCE_TRANSFORM and tuple(bounds) != SOURCE_BOUNDS:
        raise ValueError("Smooth transform extrema differ from the pinned release")
    return low, high


def decode_density(encoded, bounds, transform_id):
    low, high = checked_bounds(bounds, transform_id)
    z = np.asarray(encoded, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite encoded density")
    return low + (high - low) * np.maximum(z, 0) ** 2


def validate_label(contract):
    if not isinstance(contract, dict) or not contract.get("path"):
        raise ValueError("Declared label needs a dataset path and physical metadata")
    qty, unit = contract.get("quantity"), contract.get("unit")
    if (qty, unit) == ("encoded_density", "dimensionless"):
        checked_bounds(contract.get("bounds"), contract.get("transform_id"))
    elif (qty, unit) != ("density", "lattice_density") or contract.get(
        "transform_id"
    ) != "identity-density-v1":
        raise ValueError("Incompatible label quantity, unit or transform")


def band_mean(field, weights, band):
    a, b = band
    if not 0 <= a < b <= len(field):
        return None
    w = weights[a:b]
    total = w.sum()
    if total <= 0:
        return None
    return float((field[a:b] * w).sum() / total)


def difference(field, weights, upstream, downstream):
    a, b = (band_mean(field, weights, section) for section in (upstream, downstream))
    return None if a is None or b is None else a - b


def field_observables(density, fill):
    rho, solid = plane(density), plane(fill)
    if np.min(solid) < 0 or np.max(solid) > 1:
        raise ValueError("Solid fraction outside [0,1]")
    weights = 1 - solid
    centers = np.arange(len(rho))[:, None] + 0.5
    output = {}
    for name, bands in REGIONS.items():
        value = difference(rho, weights, *bands)
        prefix = "" if name == "domain" else "material_"
        sep = difference(centers, weights, bands[1], bands[0])
        output[prefix + "tap_distance_stored_pixels"] = sep
        output[prefix + "density_difference_lattice"] = value
        output[prefix + "pressure_drop_lattice"] = (
            None if value is None else PROTOCOL["lattice_cs_squared"] * value
        )
        output[prefix + "region_status"] = (
            "no_fluid_support" if value is None else "available"
        )
    return output


def evaluate_row(z, fill, artifact, reference=None, label_contract=None):
    """Evaluate a frozen model. Pass a reference only after dataset compatibility validation."""
    z = plane(z)
    rho = decode_density(z, artifact["source_bounds"], artifact["target_transform_id"])
    row = field_observables(rho, fill)
    row.update(
        pred_below_zero_fraction=float(np.mean(z < 0)),
        pred_above_one_fraction=float(np.mean(z > 1)),
        legacy_inlet_observable=float(np.mean(np.maximum(z[:12], 0) ** 2)),
        si_pressure_status=PROTOCOL["si_pressure_status"],
        permeability_status=PROTOCOL["permeability_status"],
    )
    if reference is None:
        return row
    validate_label(label_contract)
    y = plane(reference)
    if label_contract["quantity"] == "density":
        truth = y
    else:
        if np.any(y < 0):
            raise ValueError("Negative reference conflicts with square-root encoding")
        truth = decode_density(
            y, label_contract["bounds"], label_contract["transform_id"]
        )
        if label_contract["transform_id"] == artifact["target_transform_id"] and list(
            label_contract["bounds"]
        ) == list(artifact["source_bounds"]):
            error = z - y
            row["raw_encoded_rmse"] = float(np.sqrt(np.mean(error**2)))
            row["raw_encoded_mae"] = float(np.mean(np.abs(error)))
            norm = np.sqrt(np.sum(y * y))
            row["raw_encoded_rel_l2"] = (
                float(np.sqrt(np.sum(error * error)) / norm) if norm else None
            )
    row["reference_below_source_min_fraction"] = float(
        np.mean(truth < artifact["source_bounds"][3])
    )
    delta = rho - truth
    row["gauge_pressure_lattice_rmse"] = float(
        np.sqrt(np.mean(delta**2)) * PROTOCOL["lattice_cs_squared"]
    )
    gauge = truth - PROTOCOL["gauge_reference_density"]
    norm = np.sqrt(np.sum(gauge**2))
    row["gauge_pressure_lattice_rel_l2"] = (
        float(np.sqrt(np.sum(delta**2)) / norm) if norm else None
    )
    targets = field_observables(truth, fill)
    for key in (
        "pressure_drop_lattice",
        "material_pressure_drop_lattice",
        "density_difference_lattice",
        "material_density_difference_lattice",
    ):
        target = targets[key]
        row[key + "_ref"] = target
        row[key + "_ae"] = None if target is None else abs(row[key] - target)
        if "pressure" in key:
            valid = (
                target is not None
                and abs(target) > PROTOCOL["relative_drop_floor_lattice"]
            )
            row[key + "_rel_error"] = (
                float(row[key + "_ae"] / abs(target)) if valid else None
            )
    return row
