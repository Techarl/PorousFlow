"""Metered replication of the frozen Smooth and combined fill FNO fits at seeds 43 and 44."""

import argparse
import csv
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import dual_a_deep_train as frozen
import h5py
import torch
from dual_a_deep_eval import digest
from dual_a_deep_report import matches_windows_record

ROOT = frozen.ROOT
JOB = "final-a-fill-s43-s44"
MODELS = ("smooth_fill", "combined_fill")
SEEDS = (43, 44)
OUT = ROOT / "artifacts/final_a" / JOB


def fit_seed(seed, source, upstream, out):
    manifest = ROOT / "reports/dual_a_cpu/manifest.csv"
    config = json.loads(
        (ROOT / "reports/dual_a_deep/combined/inputs.json").read_bytes()
    )
    if not matches_windows_record(manifest, config["manifest_sha256"]):
        raise ValueError("Manifest differs from seed 42")
    if frozen.revision(upstream) != config["upstream"]:
        raise ValueError("Different upstream architecture")
    sys.path.insert(0, str(upstream / "permFNO"))
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # This constant controls both initialization and the DataLoader in the archived trainer.
    # Its scope is the single-seed child process. The original source stays frozen.
    frozen.SEED = seed
    with manifest.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["group_split"] == "official_validation"]
    if (
        len(train) != 1311
        or len(valid) != 157
        or {r["group"] for r in train} & {r["group"] for r in valid}
    ):
        raise ValueError("Training and validation membership changed")
    with ExitStack() as stack:
        files = {}
        for name, expected in config["sources"].items():
            p = source / "data/raw" / name
            if digest(p) != expected:
                raise ValueError(f"Data differs from seed 42: {name}")
            files[name] = stack.enter_context(h5py.File(p))
        out.mkdir(parents=True, exist_ok=False)
        for label in MODELS:
            members = [
                r for r in train if label == "combined_fill" or r["domain"] == "smooth"
            ]
            model, stats = frozen.fit(
                "fno",
                frozen.Fields(members, files, False),
                frozen.FINAL_STEPS,
                1e-3,
                "cuda",
            )
            predictions = frozen.evaluate(
                model, frozen.Fields(valid, files, False), "cuda"
            )
            checkpoint = out / (label + ".pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "kind": "fno",
                    "with_sdf": False,
                    "scale": frozen.PRESSURE_SCALE,
                    "seed": seed,
                },
                checkpoint,
            )
            stats.update(
                seed=seed,
                model=label,
                checkpoint_sha256=digest(checkpoint),
                parameters=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),
            )
            frozen.write_csv(out / (label + ".csv"), predictions)
            (out / (label + ".json")).write_text(
                json.dumps(stats, indent=2, allow_nan=False)
            )
            print(seed, label, stats["seconds"], flush=True)
            del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "repo")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    records = args.source / "artifacts/g7_models/gpu_jobs"
    if not any(
        m["status"] == "running" and m["stage"] == "side-g7plus-" + JOB
        for m in (json.loads(p.read_bytes()) for p in records.glob("*.json"))
    ):
        raise RuntimeError("Requires the primary scheduler meter for " + JOB)
    if args.seed:
        fit_seed(args.seed, args.source, args.upstream, OUT / str(args.seed))
        return
    # One interpreter per seed preserves seed 42's first-import and model-construction order.
    for seed in SEEDS:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--seed",
                str(seed),
                "--source",
                str(args.source),
                "--upstream",
                str(args.upstream),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
