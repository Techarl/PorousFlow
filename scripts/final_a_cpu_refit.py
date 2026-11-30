"""Refit one pressure FNO on CPU using the archived protocol and starting weights."""

import argparse
import importlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import h5py
import torch
from dual_a_deep_report import matches_windows_record, read_csv
from final_a_matched import SEEDS, state_hash
from final_a_train import ROOT, digest, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "repo/data/raw")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument(
        "--model",
        choices=["smooth_fill", "combined_fill", "smooth_matched"],
        required=True,
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=frozen.FINAL_STEPS,
        help="Original comparison uses 1640",
    )
    args = parser.parse_args()
    if args.out.exists() or args.steps < 1:
        parser.error("Use a new output directory and a positive update count")
    config = json.loads(
        (ROOT / "reports/dual_a_deep/combined/inputs.json").read_bytes()
    )
    manifest = ROOT / "reports/dual_a_cpu/manifest.csv"
    if frozen.revision(args.upstream) != config[
        "upstream"
    ] or not matches_windows_record(manifest, config["manifest_sha256"]):
        raise ValueError("Different upstream model or split manifest")
    sys.path.insert(0, str(args.upstream / "permFNO"))
    if args.model != "smooth_fill":
        importlib.import_module("models.fno")
    frozen.SEED = args.seed
    torch.set_num_threads(1)
    audit = json.loads((ROOT / "reports/final_a/init_audit.json").read_bytes())
    key = (
        "cold_smooth_init_sha256"
        if args.model == "smooth_fill"
        else "warm_combined_init_sha256"
    )
    expected = audit[str(args.seed)][key]
    build = frozen.make_model

    def checked_model(kind):
        model = build(kind)
        if state_hash(model) != expected:
            raise ValueError("Initial state differs from the pinned research run")
        return model

    rows = read_csv(manifest)
    train = [
        r
        for r in rows
        if r["split"] == "train"
        and (args.model == "combined_fill" or r["domain"] == "smooth")
    ]
    valid = [r for r in rows if r["group_split"] == "official_validation"]
    with ExitStack() as stack:
        files = {}
        for name in sorted({r["file"] for r in train + valid}):
            path = args.data / name
            if digest(path) != config["sources"][name]:
                raise ValueError(f"Changed HDF5 input: {name}")
            files[name] = stack.enter_context(h5py.File(path))
        with patch.object(frozen, "make_model", checked_model):
            model, stats = frozen.fit(
                "fno", frozen.Fields(train, files, False), args.steps, 1e-3, "cpu"
            )
        scores = frozen.evaluate(model, frozen.Fields(valid, files, False), "cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "model": model.state_dict(),
            "seed": args.seed,
            "kind": "fno",
            "with_sdf": False,
            "scale": frozen.PRESSURE_SCALE,
        },
        args.out / "weights.pt",
    )
    frozen.write_csv(args.out / "scores.csv", scores)
    stats.update(
        device="cpu", model=args.model, seed=args.seed, initial_state_sha256=expected
    )
    (args.out / "fit.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
