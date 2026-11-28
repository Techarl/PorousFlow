"""Predict encoded fields from HDF5 fill geometry, with or without labels."""

import argparse
from pathlib import Path

from inference import export_batch


def predict(args):
    out = export_batch(
        args.input, args.member, args.checkpoint, args.device, args.batch, args.limit
    )
    print(out, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("member", help="Local run ID / member, e.g. decoder-example/C-42")
    p.add_argument("input", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--checkpoint", choices=["best", "latest"], default="best")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    predict(p.parse_args())
