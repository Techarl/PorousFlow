"""Evaluate frozen fields on the complete official Smooth validation file."""

import argparse
import hashlib
import json
import time
import uuid

import h5py
import numpy as np
import pandas as pd
import torch
from inference import checkpoint_path, model_for, predict_fields
from model_catalog import MODELS
from smoke import REV, ROOT, revision


def pressure_lu(encoded, bounds):
    offset, scale, power, low, high = bounds
    if (offset, scale, power) != (0, 1, 0.5) or not low < high:
        raise ValueError("Expected release Sandstone min-max/square-root encoding")
    return (
        (low - 1)
        + (high - low) * np.maximum(np.asarray(encoded, dtype=np.float64), 0) ** 2
    ) / 3


def diagnostics(pred, truth, fill, bounds):
    p, t = (pressure_lu(v, bounds) for v in (pred, truth))
    # Macroscopic band readouts. Include the width used by upstream evaluation.
    pin, pout = p[:12].mean(), p[-12:].mean()
    tin, tout = t[:12].mean(), t[-12:].mean()
    drop, ref = pin - pout, tin - tout
    row = {
        "inlet_pred": pin,
        "inlet_ref": tin,
        "outlet_pred": pout,
        "outlet_ref": tout,
        "drop_pred": drop,
        "drop_ref": ref,
        "drop_ae": abs(drop - ref),
        "inverse_drop_rel_error": abs(ref / drop - 1) if min(drop, ref) > 0 else None,
        "encoded_rel_l2": np.linalg.norm(pred - truth) / np.linalg.norm(truth),
        "below_zero": np.mean(pred < 0),
        "above_one": np.mean(pred > 1),
    }
    fluid = fill[32:-32, 1:-1] == 0
    delta = (p - t)[32:-32, 1:-1]
    for axis, label in enumerate(("x", "y")):
        valid = np.take(fluid, range(fluid.shape[axis] - 1), axis=axis) & np.take(
            fluid, range(1, fluid.shape[axis]), axis=axis
        )
        edge_error = np.diff(delta, axis=axis)[valid]
        row["gradient_" + label + "_rmse"] = (
            np.sqrt(np.mean(edge_error**2)) if edge_error.size else None
        )
        row["edges_" + label] = edge_error.size
    return row


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(device):
    source = ROOT / "data/raw/smooth_validation_2D.h5"
    key = "physical-" + uuid.uuid4().hex[:10]
    out = ROOT / "artifacts" / key
    out.mkdir()
    result = {
        "code": revision(ROOT),
        "upstream": REV,
        "dataset": source.name,
        "sha256": sha(source),
        "device": device,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "models": {},
    }
    with h5py.File(source, "r") as f:
        bounds = f["bounds"][:]
        result["bounds"] = bounds.tolist()
        for name, spec in MODELS.items():
            start = time.perf_counter()
            model = model_for(spec, "latest", device)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            rows = []
            for i in range(0, len(f["name"]), 4):
                fill = f["input/fill"][i : i + 4]
                pred = predict_fields(model, fill, device)
                for j, (a, b, x) in enumerate(
                    zip(pred, f["output/p"][i : i + 4], fill, strict=True), i
                ):
                    rows.append(
                        dict(
                            row=j,
                            name=f["name"].asstr()[j],
                            **diagnostics(a[0], b[0], x[0], bounds),
                        )
                    )
            df = pd.DataFrame(rows)
            df.to_parquet(out / (spec.split("/")[0] + ".parquet"), index=False)
            inv = df.inverse_drop_rel_error.dropna()
            result["models"][name] = {
                "member": spec,
                "sha256": sha(checkpoint_path(spec, "latest")),
                "rows": len(rows),
                "encoded_rel_l2": float(df.encoded_rel_l2.mean()),
                "inlet_mae": (df.inlet_pred - df.inlet_ref).abs().mean(),
                "outlet_mae": (df.outlet_pred - df.outlet_ref).abs().mean(),
                "drop_mae": df.drop_ae.mean(),
                "drop_ref_range": [df.drop_ref.min(), df.drop_ref.max()],
                "invalid_drops": len(df) - len(inv),
                "inverse_drop_median": inv.median(),
                "inverse_drop_p90": inv.quantile(0.9),
                "gradient_x_rmse": df.gradient_x_rmse.mean(),
                "gradient_y_rmse": df.gradient_y_rmse.mean(),
                "gradient_valid_rows": [
                    int(df.gradient_x_rmse.count()),
                    int(df.gradient_y_rmse.count()),
                ],
                "seconds": time.perf_counter() - start,
                "allocated_bytes": torch.cuda.max_memory_allocated()
                if device == "cuda"
                else None,
            }
            del model
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    from collect_validation import track_result

    track_result(key)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(parser.parse_args().device)
