"""Measure numerical parity and latency of the registered compact predictor on four rows."""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from inference import model_for, predict_fields
from s4_infer import load_artifact, read_data_manifest, sha
from smoke import ROOT, revision


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def measure(device, model_manifest, data_manifest):
    data = read_data_manifest(data_manifest)
    assert data["sha256"] == sha(data["h5_path"])
    with h5py.File(data["h5_path"]) as f:
        x = f["input/fill"][[0, 7, 59, 87]]
    start = time.perf_counter()
    net, artifact = load_artifact(model_manifest, device)
    sync(device)
    load_s = time.perf_counter() - start
    t = time.perf_counter()
    p = predict_fields(net, x, device)
    first_s = time.perf_counter() - t
    old = model_for(artifact["member"], artifact["checkpoint"], device)
    baseline = predict_fields(old, x, device)
    diff = np.abs(p - baseline)
    tol = {"atol": 1e-5, "rtol": 1e-4}
    assert np.allclose(p, baseline, **tol)
    results = {
        "device": device,
        "torch": str(torch.__version__),
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "revision": revision(ROOT),
        "sha256": artifact["weights_sha256"],
        "model_manifest_sha256": sha(model_manifest),
        "dataset": data["dataset_id"],
        "rows": [0, 7, 59, 87],
        "cpu_threads": torch.get_num_threads(),
        "load_and_verify_to_device_s": load_s,
        "first_batch4_including_transfers_s": first_s,
        "same_device_legacy_max_abs": float(diff.max()),
        "same_device_tolerance": tol,
        "warm_forward": {},
    }
    if device == "cuda":
        cpu = model_for(artifact["member"], artifact["checkpoint"], "cpu")
        cpu_pred = predict_fields(cpu, x, "cpu")
        cross_tol = {"atol": 3e-5, "rtol": 3e-4}
        assert np.allclose(p, cpu_pred, **cross_tol)
        results.update(
            cpu_cuda_max_abs=float(np.max(np.abs(p - cpu_pred))),
            cpu_cuda_tolerance=cross_tol,
        )
    with torch.inference_mode():
        for n in (1, 4):
            sample = torch.tensor(x[:n], device=device)
            for _ in range(4):
                net(sample)
            sync(device)
            t = time.perf_counter()
            for _ in range(20):
                net(sample)
            sync(device)
            ms = (time.perf_counter() - t) * 1000 / 20
            results["warm_forward"][str(n)] = {
                "repeats": 20,
                "warmups": 4,
                "ms_per_batch": ms,
                "ms_per_item": ms / n,
            }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument(
        "--model", type=Path, default=ROOT / "data/metadata/s4_models/compact-42.json"
    )
    p.add_argument("--data", type=Path, default=ROOT / "data/metadata/s4_smooth.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    result = measure(args.device, args.model, args.data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(args.output)
