"""Evaluate a registered checkpoint and dataset with recoverable batch outputs."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from decoder_trial import build
from evaluate_models import POD
from filelock import FileLock
from inference import predict_fields
from s4_protocol import (
    PROTOCOL,
    SOURCE_BC,
    SOURCE_TRANSFORM,
    checked_bounds,
    evaluate_row,
    validate_label,
)
from smoke import REV, ROOT, revision

RESULT_FILES = ("predictions.h5", "index.parquet", "index.csv")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def put_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_data_manifest(path):
    data = read_json(path)
    for key in ("dataset_id", "source", "role", "geometry_origin", "h5_path", "sha256"):
        if not data.get(key):
            raise ValueError(f"Incomplete dataset metadata: {key}")
    if (
        data.get("axes") != ["row", "channel", "x", "y"]
        or data.get("fill_semantics") != "solid_fraction"
        or data.get("flow_axis") != "+x"
    ):
        raise ValueError(
            "Input contract requires row/channel/x/y, solid_fraction and +x flow"
        )
    bc = data.get("bc", "unknown")
    if bc not in (SOURCE_BC, "unknown"):
        raise ValueError(f"Incompatible boundary conditions: {bc}")
    if "label" not in data:
        raise ValueError("Declare label metadata or explicit null")
    if data["label"] is not None:
        validate_label(data["label"])
    if data["geometry_origin"] not in ("source_domain", "external"):
        raise ValueError("Unknown geometry_origin")
    evidence = data.get("comparison_evidence", {})
    supported = bc == SOURCE_BC and (
        data["geometry_origin"] == "source_domain"
        or all(
            evidence.get(k)
            for k in (
                "matched_solver_config_sha256",
                "passed_bridge_run",
                "postprocessing_version",
            )
        )
    )
    data["physics_status"] = "source_protocol" if supported else "unverified"
    data["evaluation_status"] = (
        "geometry_only"
        if data["label"] is None
        else "unverified_physics"
        if not supported
        else "labeled_comparable"
    )
    data["h5_path"] = str((ROOT / data["h5_path"]).resolve())
    return data


def read_artifact(path):
    a = read_json(path)
    if (
        a.get("upstream_commit") != REV
        or a.get("target_transform_id") != SOURCE_TRANSFORM
    ):
        raise ValueError("Incompatible model revision or transform")
    checked_bounds(a["source_bounds"], a["target_transform_id"])
    c = a["input_contract"]
    if (
        c.get("axes") != ["row", "channel", "x", "y"]
        or c.get("shape") != [None, 1, 320, 256]
        or c.get("fill") != "solid_fraction"
        or c.get("flow") != "+x"
    ):
        raise ValueError("Incompatible model input contract")
    if a["output_contract"].get("quantity") != "encoded_lattice_density" or a[
        "output_contract"
    ].get("shape") != [None, 1, 320, 256]:
        raise ValueError("Incompatible model output")
    return a


def load_artifact(model_manifest, device):
    a = read_artifact(model_manifest)
    weight = ROOT / a["weights_path"]
    if sha(weight) != a["weights_sha256"]:
        raise ValueError("Checkpoint SHA-256 mismatch")
    if revision(ROOT.parent / "upstream") != REV:
        raise ValueError("Unexpected upstream revision")
    upstream = str(ROOT.parent / "upstream/permFNO")
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(weight, map_location="cpu", weights_only=True)
    cfg = a["full_model_config"]
    if a["member"].endswith("/POD"):
        model = POD(state)
    else:
        model = build(
            a["member"].split("/")[1].split("-")[0], cfg["modes"], cfg["layers"]
        )
        model.load_state_dict(state["model"], strict=True)
    if sum(p.numel() for p in model.parameters()) != a["trainable_parameters"]:
        raise ValueError("Model parameter count differs from artifact")
    return model.eval().to(device), a


def check_source(f, data):
    geom = f.get("input/fill")
    if (
        geom is None
        or geom.ndim != 4
        or geom.shape[1:] != (1, 320, 256)
        or not len(geom)
    ):
        raise ValueError("Expected nonempty geometry array [N,1,320,256]")
    if "name" in f and f["name"].shape != (len(geom),):
        raise ValueError("Source names do not match row count")
    label = data["label"]
    if label is not None:
        if label["path"] not in f or f[label["path"]].shape != geom.shape:
            raise ValueError("Label/geometry shape mismatch")
        if (
            label["quantity"] == "encoded_density"
            and "bounds" in f
            and not np.array_equal(f["bounds"][:], label["bounds"])
        ):
            raise ValueError("Manifest bounds differ from source HDF5")
    return len(geom)


def output_summary(folder):
    frame = pd.read_parquet(folder / "index.parquet")
    scores = {}
    for key in (
        "raw_encoded_rmse",
        "raw_encoded_mae",
        "gauge_pressure_lattice_rel_l2",
        "pressure_drop_lattice_ae",
        "pressure_drop_lattice_rel_error",
        "material_pressure_drop_lattice_ae",
    ):
        if key in frame:
            values = frame[key].dropna()
            scores[key] = {
                "valid_rows": len(values),
                "mean": float(values.mean()) if len(values) else None,
            }
    if "raw_encoded_rmse" in frame:
        scores["pixel_pooled_encoded_rmse"] = float(
            np.sqrt(np.mean(frame.raw_encoded_rmse**2))
        )
    return scores


def _export(model_manifest, data_manifest, output, device, batch, limit, resume):
    start = time.perf_counter()
    data = read_data_manifest(data_manifest)
    if sha(data["h5_path"]) != data["sha256"]:
        raise ValueError("Dataset SHA-256 mismatch")
    if batch < 1 or (limit is not None and limit < 1):
        raise ValueError("Positive row limit and batch required")
    # Only numerical implementation changes invalidate a partial export.
    code_hashes = {
        p: sha(ROOT / "scripts" / p)
        for p in (
            "s4_infer.py",
            "s4_protocol.py",
            "inference.py",
            "decoder_trial.py",
            "evaluate_models.py",
        )
    }
    signature = {
        "model_manifest_sha256": sha(model_manifest),
        "dataset_manifest_sha256": sha(data_manifest),
        "protocol": PROTOCOL,
        "implementation": code_hashes,
        "device": device,
        "batch": batch,
        "limit": limit,
        "torch": str(torch.__version__),
    }
    lineage = {}
    if data.get("row_manifest"):
        lineage_path = ROOT / data["row_manifest"]
        signature["row_manifest_sha256"] = sha(lineage_path)
        entries = read_json(lineage_path)["samples"]
        lineage = {
            entry["h5_row"]: entry
            for entry in entries
            if entry.get("h5_row") is not None
        }
    partial = output.with_name(output.name + ".partial")
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        summary = read_json(output / "summary.json")
        if summary["signature"] != signature or any(
            sha(output / k) != summary["sha256"][k] for k in RESULT_FILES
        ):
            raise ValueError("Completed export signature or checksums differ")
        return output
    partial.mkdir(exist_ok=resume)
    state = partial / "progress.json"
    if state.exists():
        progress = read_json(state)
        if progress["signature"] != signature:
            raise ValueError("Partial run configuration differs")
    else:
        progress = {"signature": signature, "chunks": {}}
        put_json(state, progress)
    load_start = time.perf_counter()
    model, artifact = load_artifact(model_manifest, device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    infer_seconds = 0.0
    computed = 0
    rows = []
    with h5py.File(data["h5_path"], "r") as f:
        n = check_source(f, data)
        n = min(n, limit) if limit else n
        geom = f["input/fill"]
        label = (
            data["label"] if data["evaluation_status"] == "labeled_comparable" else None
        )
        for i in range(0, n, batch):
            stop = min(i + batch, n)
            chunk = partial / f"rows-{i}.npz"
            if chunk.exists() and sha(chunk) == progress["chunks"].get(str(i)):
                continue
            fills = geom[i:stop]
            tick = time.perf_counter()
            pred = predict_fields(model, fills, device)
            infer_seconds += time.perf_counter() - tick
            computed += len(pred)
            records = []
            for j, (z, fill) in enumerate(zip(pred, fills, strict=True), i):
                rec = evaluate_row(
                    z, fill, artifact, f[label["path"]][j] if label else None, label
                )
                rec.update(
                    row=j,
                    name=f["name"].asstr()[j] if "name" in f else str(j),
                    source=data["source"],
                    dataset_id=data["dataset_id"],
                    geometry_origin=data["geometry_origin"],
                    split_role=data["role"],
                    physics_status=data["physics_status"],
                    evaluation_status=data["evaluation_status"],
                )
                for key in ("parent_id", "material_id", "original_sample_id"):
                    if key in f:
                        val = f[key][j]
                        rec[key] = val.decode() if isinstance(val, bytes) else str(val)
                if data.get("row_manifest"):
                    entry = lineage.get(j, {})
                    if entry.get("original_sample_id") != rec["name"]:
                        raise ValueError(
                            "Lineage manifest and HDF5 sample identity disagree"
                        )
                    rec.update(
                        {
                            k: entry[k]
                            for k in ("parent_id", "material_id", "original_sample_id")
                        }
                    )
                records.append(rec)
            temp = partial / "chunk.tmp"
            with temp.open("wb") as stream:
                np.savez(
                    stream, pred=pred, records=json.dumps(records, allow_nan=False)
                )
            os.replace(temp, chunk)
            progress["chunks"][str(i)] = sha(chunk)
            temp = partial / "progress.tmp"
            put_json(temp, progress)
            os.replace(temp, state)
    # Publish a complete directory. Verified chunks permit a fresh assembly after interruption.
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "publish"
        dest.mkdir()
        with h5py.File(dest / "predictions.h5", "w") as h:
            fields = h.create_dataset("prediction", shape=(n, 1, 320, 256), dtype="f4")
            h.attrs.update(
                artifact_id=artifact["artifact_id"],
                weights_sha256=artifact["weights_sha256"],
                dataset_id=data["dataset_id"],
                target_transform_id=artifact["target_transform_id"],
                source_bounds=artifact["source_bounds"],
            )
            for i in range(0, n, batch):
                with np.load(partial / f"rows-{i}.npz", allow_pickle=False) as pack:
                    fields[i : min(i + batch, n)] = pack["pred"]
                    rows.extend(json.loads(str(pack["records"])))
        table = pd.DataFrame(rows)
        table.to_parquet(dest / "index.parquet", index=False)
        table.to_csv(dest / "index.csv", index=False)
        summary = {
            "signature": signature,
            "code": revision(ROOT),
            "upstream": REV,
            "model": artifact["artifact_id"],
            "weights_sha256": artifact["weights_sha256"],
            "checkpoint_epoch": artifact["checkpoint_epoch"],
            "parameters": artifact["trainable_parameters"],
            "checkpoint_bytes": artifact["checkpoint_bytes"],
            "inference_state_bytes": artifact["inference_state_bytes"],
            "dataset": data["dataset_id"],
            "dataset_sha256": data["sha256"],
            "rows": n,
            "computed_this_invocation": computed,
            "metrics": output_summary(dest),
            "physics_status": data["physics_status"],
            "evaluation_status": data["evaluation_status"],
            "sha256": {key: sha(dest / key) for key in RESULT_FILES},
            "load_seconds": load_seconds,
            "forward_including_transfers_seconds": infer_seconds,
            "elapsed_including_io_seconds": time.perf_counter() - start,
        }
        put_json(dest / "summary.json", summary)
        dest.rename(output)
    # Remove only files created by this run. Leave unknown files untouched.
    for i in range(0, n, batch):
        (partial / f"rows-{i}.npz").unlink()
    state.unlink()
    if not any(partial.iterdir()):
        partial.rmdir()
    return output


def run_export(
    model_manifest,
    data_manifest,
    output,
    device="cpu",
    batch=4,
    limit=None,
    resume=False,
):
    output = Path(output).resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(output) + ".lock", timeout=0):
        return _export(
            model_manifest, data_manifest, output, device, batch, limit, resume
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    dest = a.output or ROOT / "artifacts" / ("s4-infer-" + uuid.uuid4().hex[:10])
    print(run_export(a.model, a.data, dest, a.device, a.batch, a.limit, a.resume))
