"""Freeze one-thread, geometry-only predictions for the five original native solver controls."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from g7_geometry_predict import load_baselines, predict_mask
from g7_models import infer
from g7_native_data import ROOT, digest, document
from threadpoolctl import threadpool_limits

CONTROLS = ROOT / "data/metadata/g7_controls.json"
RELEASE = ROOT / "data/releases/g7/trt_model_controls.npz"
OUT = ROOT / "reports/g7_trt_model_controls"
SEAL = OUT / "predictions.json"
MODELS = ("fill_drop", "fill_mixed", "sdf_drop")


def freeze():
    controls = document(CONTROLS)["rows"]
    if len(controls) != 5:
        raise ValueError("Expected five original geometry controls")
    lock = document(ROOT / "reports/g7_confirmation_lock.json")
    selected_path = ROOT / "reports/g7_models/native/selection.json"
    selection = document(selected_path)
    if lock["primary_selection_sha256"] != digest(selected_path, text=True):
        raise ValueError("Foreign sealed weights")
    if set(r["id"] for r in controls) & set(
        selection["train_ids"] + selection["dev_ids"]
    ):
        raise ValueError(
            "Original numerical controls unexpectedly used as a fit or selection geometry"
        )
    ridge, pod, sig = load_baselines()
    ids = [r["id"] for r in controls]
    arrays = {"sample_id": np.asarray(ids)}
    geometry = []
    for r in controls:
        mask = ROOT / r["mask_path"]
        if digest(mask) != r["mask_sha256"]:
            raise ValueError("Control mask changed")
        geometry.append(predict_mask(mask, ridge, pod))
    for model in ("linear_pressure", "pod_pressure"):
        arrays[model] = np.stack([x[model] for x in geometry])
    weights = {}
    for m in selection["members"]:
        if m["recipe"] not in MODELS:
            continue
        p = ROOT / m["checkpoint"]
        if digest(p) != m["weights_sha256"]:
            raise ValueError("Changed prediction checkpoint")
        key = f"{m['recipe']}_{m['seed']}"
        arrays[key] = infer(p, [x["solid"] for x in geometry], device="cpu", batch=1)
        weights[key] = {
            "path": m["checkpoint"],
            "sha256": m["weights_sha256"],
            "fit_contract_sha256": m["contract_hash"],
        }
    if len(weights) != 9:
        raise ValueError("Missing member")
    for k, v in arrays.items():
        if k != "sample_id" and (v.shape != (5, 160, 128) or not np.isfinite(v).all()):
            raise ValueError("Bad predictor output")
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    name = RELEASE.relative_to(ROOT).as_posix()
    src = [
        "scripts/g7_trt_control_predictions.py",
        "scripts/g7_geometry_predict.py",
        "scripts/g7_geometry.py",
        "scripts/g7_predict_baselines.py",
        "scripts/g7_scoring.py",
        "scripts/g7_models.py",
        "scripts/g6_models.py",
        "research/g7_trt_frozen_models.md",
    ]
    upstream = subprocess.check_output(
        ["git", "-C", str(ROOT.parent / "upstream"), "rev-parse", "HEAD"], text=True
    ).strip()
    return data, dict(
        geometry_only=True,
        cpu_threads=1,
        batch_size=1,
        source_control_manifest_sha256_lf=digest(CONTROLS, text=True),
        source_controls=[
            {"id": r["id"], "mask_sha256": r["mask_sha256"]} for r in controls
        ],
        selection_sha256_lf=lock["primary_selection_sha256"],
        source_sha256_lf={k: digest(ROOT / k, text=True) for k in src},
        upstream_commit=upstream,
        weights=weights,
        geometry_baseline_hashes=sig,
        archive=name,
        archive_sha256=hashlib.sha256(data).hexdigest(),
        field_sha256={
            k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for k, v in arrays.items()
            if k != "sample_id"
        },
        pressure_field_shape=[160, 128],
        fields=55,
        torch_version=torch.__version__,
        numpy_version=np.__version__,
    )


def main(verify):
    data, record = freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    if SEAL.exists():
        if (
            document(SEAL) != record
            or not RELEASE.is_file()
            or digest(RELEASE) != record["archive_sha256"]
        ):
            raise ValueError("Sealed predictions differ from recomputation")
    elif verify:
        raise ValueError("A published prediction archive is required")
    else:
        if RELEASE.exists() and RELEASE.read_bytes() != data:
            raise ValueError("Conflicting prediction archive")
        if not RELEASE.exists():
            RELEASE.write_bytes(data)
        SEAL.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    print(55, "native fields", record["archive_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main(args.verify)
