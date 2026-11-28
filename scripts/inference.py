"""Local checkpoint inference and atomic HDF5/Parquet exports on the stored grid."""

import hashlib
import json
import sys
import tempfile
import uuid
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from evaluate_models import load_predictor
from smoke import REV, ROOT, revision


def checkpoint_path(member, checkpoint):
    run, key = member.split("/")
    folder = ROOT / "artifacts" / run
    return (
        folder / "pod_mlp.pt" if key == "POD" else folder / key / (checkpoint + ".pt")
    )


def model_for(member, checkpoint, device):
    upstream = ROOT.parent / "upstream"
    if revision(upstream) != REV:
        raise ValueError("Unexpected upstream revision")
    path = str(upstream / "permFNO")
    if path not in sys.path:
        sys.path.insert(0, path)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return load_predictor(member, checkpoint).to(device).eval()


@torch.inference_mode()
def predict_fields(model, geometry, device):
    fill = np.asarray(geometry, dtype=np.float32)
    if fill.ndim != 4 or fill.shape[1:] != (1, 320, 256):
        raise ValueError("Expected geometry [N,1,320,256]")
    if not np.isfinite(fill).all() or (fill < 0).any() or (fill > 1).any():
        raise ValueError("Fill must be finite and between zero and one")
    result = model(torch.as_tensor(fill, device=device))
    if result.shape != fill.shape or not result.isfinite().all():
        raise ValueError("Invalid model output")
    return result.cpu().numpy()


def export_batch(
    source_path,
    member,
    checkpoint="latest",
    device="cpu",
    batch=4,
    limit=None,
    output_root=None,
    source_name=None,
):
    output_root = Path(output_root or ROOT / "artifacts")
    output_root.mkdir(exist_ok=True, parents=True)
    out = output_root / ("predictions-" + uuid.uuid4().hex)
    source_name = source_name or str(source_path)
    model = model_for(member, checkpoint, device)
    weights = checkpoint_path(member, checkpoint)
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    records = []
    with tempfile.TemporaryDirectory(dir=output_root) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        with (
            h5py.File(source_path, "r") as source,
            h5py.File(stage / "predictions.h5", "x") as sink,
        ):
            if "input/fill" not in source:
                raise ValueError("Missing /input/fill")
            geom = source["input/fill"]
            if geom.ndim != 4 or geom.shape[1:] != (1, 320, 256) or batch < 1:
                raise ValueError("Expected [N,1,320,256] and positive batch")
            n = len(geom) if limit is None else min(limit, len(geom))
            if n < 1:
                raise ValueError("No rows selected")
            target = source.get("output/p")
            if target is not None and target.shape != geom.shape:
                raise ValueError("Target and geometry shapes differ")
            names = source.get("name")
            if names is not None and names.shape != (len(geom),):
                raise ValueError("Names and geometry rows differ")
            fields = sink.create_dataset(
                "prediction", shape=(n, 1, 320, 256), dtype=np.float32
            )
            sink.attrs.update(
                units="encoded simulation field",
                member=member,
                source=source_name,
                checkpoint_sha256=digest,
            )
            for i in range(0, n, batch):
                stop = min(i + batch, n)
                values = predict_fields(model, geom[i:stop], device)
                fields[i:stop] = values
                for j, sample in enumerate(values, i):
                    rec = {
                        "row": j,
                        "name": names.asstr()[j] if names is not None else str(j),
                        "encoded_min": float(sample.min()),
                        "encoded_mean": float(sample.mean()),
                        "encoded_max": float(sample.max()),
                    }
                    if target is not None:
                        truth = target[j].astype(np.float64)
                        if not np.isfinite(truth).all():
                            raise ValueError("Invalid reference field")
                        err = sample - truth
                        norm = np.linalg.norm(truth)
                        rec.update(
                            encoded_mae=np.abs(err).mean(),
                            encoded_rmse=np.sqrt(np.mean(err**2)),
                            encoded_relative_l2=np.linalg.norm(err) / norm
                            if norm
                            else None,
                        )
                    records.append(rec)
        pd.DataFrame(records).to_parquet(stage / "index.parquet", index=False)
        meta = {
            "source": source_name,
            "member": member,
            "checkpoint": checkpoint if member.split("/")[1] != "POD" else "pod_mlp",
            "checkpoint_sha256": digest,
            "device": device,
            "code": revision(ROOT),
            "upstream": REV,
            "rows": n,
            "batch": batch,
            "labeled": target is not None,
        }
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2))
        stage.rename(out)
    return out
