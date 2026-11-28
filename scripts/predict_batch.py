"""Predict encoded fields from HDF5 fill geometry, with or without labels."""

import argparse
import json
import sys
import uuid
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from decoder_trial import REV, ROOT, revision
from evaluate_models import load_predictor


@torch.inference_mode()
def predict(args):
    upstream = ROOT.parent / "upstream"
    if revision(upstream) != REV:
        raise ValueError("Unexpected upstream revision")
    sys.path.insert(0, str(upstream / "permFNO"))
    model = load_predictor(args.member, args.checkpoint).to(args.device)
    out = ROOT / "artifacts" / ("predictions-" + uuid.uuid4().hex[:10])
    out.mkdir()
    rows = []
    with h5py.File(args.input, "r") as source, h5py.File(out / "predictions.h5", "x") as sink:
        geometry = source["input/fill"]
        if geometry.shape[1:] != (1, 320, 256) or args.batch < 1:
            raise ValueError("Expected encoded geometry [N,1,320,256] and positive batch")
        n = len(geometry) if args.limit is None else min(args.limit, len(geometry))
        if n < 1:
            raise ValueError("No input samples selected")
        fields = sink.create_dataset("prediction", shape=(n, 1, 320, 256), dtype=np.float32)
        sink.attrs["units"] = "encoded simulation field"
        sink.attrs["source"] = str(args.input)
        sink.attrs["member"] = args.member
        for i in range(0, n, args.batch):
            fill = torch.as_tensor(geometry[i : min(i + args.batch, n)], device=args.device)
            pred = model(fill)
            if pred.shape != fill.shape or not pred.isfinite().all():
                raise ValueError("Invalid model output")
            array = pred.cpu().numpy()
            fields[i : i + len(array)] = array
            for j, sample in enumerate(array):
                name = source["name"].asstr()[i + j] if "name" in source else str(i + j)
                rows.append(
                    {
                        "row": i + j,
                        "name": name,
                        "encoded_min": float(sample.min()),
                        "encoded_mean": float(sample.mean()),
                        "encoded_max": float(sample.max()),
                    }
                )
    pd.DataFrame(rows).to_parquet(out / "index.parquet", index=False)
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "source": str(args.input),
                "member": args.member,
                "checkpoint": args.checkpoint,
                "device": args.device,
                "code": revision(ROOT),
                "rows": len(rows),
            },
            indent=2,
        )
    )
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("member", help="Local run ID / member, e.g. decoder-example/C-42")
    p.add_argument("input", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--checkpoint", choices=["best", "latest"], default="best")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    predict(p.parse_args())
