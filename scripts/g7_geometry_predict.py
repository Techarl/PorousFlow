"""Predict pressure and resistance from a new binary mask using the frozen geometry baselines."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from g7_geometry import descriptors as native_descriptors
from g7_native_data import FIX, ROOT, digest, document
from g7_predict_baselines import restore_fit
from g7_prediction_output import save_prediction
from g7_scoring import port_active


def load_baselines():
    seal = document(ROOT / "reports/g7_confirmation_lock.json")
    path = ROOT / "reports/g7_native_baselines/expanded/fit.json"
    if digest(path, text=True) != seal["baseline_fit_sha256"]:
        raise ValueError("Geometry baseline fit differs from the confirmation lock")
    simple, shape, record = restore_fit("expanded")
    return (
        simple,
        shape,
        {
            "fit_sha256": seal["baseline_fit_sha256"],
            "weights_sha256": record["weights_sha256"],
        },
    )


def predict_mask(mask_path, simple, shape):
    raw = Path(mask_path).read_bytes()
    core = np.load(io.BytesIO(raw), allow_pickle=False)
    if core.dtype != np.bool_ or core.shape != (FIX.height, FIX.height):
        raise ValueError(
            "Expected a 128 x 128 Boolean mask in x,y order, True for solid"
        )
    geometry = native_descriptors(core)
    if not geometry["face_spans"]:
        raise ValueError("No face-connected inlet-to-outlet path")
    pad = FIX.core_bounds[0]
    solid = np.pad(core, ((pad, pad), (0, 0)))
    active = port_active(solid, False)
    inputs = SimpleNamespace(
        solid=solid,
        active=active,
        meta={"widest_path_clearance_px": geometry["clearance_px"]},
    )
    linear = simple.predict("geometry_log_ridge_profile", inputs)
    pod = shape.predict(inputs)
    drop = FIX.drop(linear)
    if not np.isfinite(linear).all() or not np.isfinite(pod).all() or drop <= 0:
        raise ValueError("Nonfinite pressure or invalid predicted pressure drop")
    return {
        "linear_pressure": linear,
        "pod_pressure": pod,
        "solid": solid,
        "active": active,
        "drop": drop,
        "resistance": drop / FIX.imposed_flux,
        "imposed_flux": FIX.imposed_flux,
        "clearance_px": geometry["clearance_px"],
        "porosity": geometry["porosity"],
        "geometry_sha256": hashlib.sha256(raw).hexdigest(),
        "gauge": "mean downstream tap is zero",
        "units": "common numerical fixture units per unit depth",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mask",
        type=Path,
        required=True,
        help="Unbuffered 128 x 128 XY Boolean solid mask (.npy)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    simple, shape, signature = load_baselines()
    values = predict_mask(args.mask, simple, shape)
    save_prediction(args.output, {**values, **signature})
    print(
        json.dumps(
            {k: values[k] for k in ("drop", "resistance", "imposed_flux", "units")}
        )
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
