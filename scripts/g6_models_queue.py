"""Wait for the frozen label prerequisites and execute one permitted model stage."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "artifacts/g6_reference/labels"
SPLIT = ROOT / "data/metadata/g6_split.json"
QUAL = ROOT / "reports/g6_reference_qualification.json"


def prerequisites(stage):
    if not QUAL.exists():
        return "pending numerical qualification"
    if not json.loads(QUAL.read_bytes())["qualified"]:
        raise ValueError("Numerical controls did not qualify this protocol")
    if not SPLIT.exists():
        return "pending group split"
    records = json.loads(SPLIT.read_bytes())["rows"]
    selected = [
        r
        for r in records
        if (
            r["split"] in ("train", "dev")
            if stage == "train"
            else r["split"] != "train"
        )
    ]
    if not selected:
        raise ValueError("No assigned cases")
    # Only observe file existence. Real and locked evaluation labels never enter training.
    n = sum((LABELS / r["sample_id"] / "result.json").is_file() for r in selected)
    if n != len(selected):
        return f"pending terminal labels: {n}/{len(selected)}"
    if stage == "evaluate" and not (ROOT / "reports/g6_models/selection.json").exists():
        return "pending complete selection seal"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument(
        "--deadline", type=float, required=True, help="Unix deadline for the study"
    )
    a = parser.parse_args()
    previous = None
    while time.time() < a.deadline:
        why = prerequisites(a.stage)
        if why is None:
            env = dict(
                os.environ,
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                POROUSFLOW_STUDY_DEADLINE=str(a.deadline),
            )
            return subprocess.run(
                [sys.executable, str(ROOT / "scripts" / f"g6_models_{a.stage}.py")],
                cwd=ROOT,
                check=False,
                env=env,
                timeout=a.deadline - time.time(),
            ).returncode
        if why != previous:
            print(why, flush=True)
            previous = why
        time.sleep(min(15, max(0.01, a.deadline - time.time())))
    raise TimeoutError("Study elapsed budget reached")


if __name__ == "__main__":
    raise SystemExit(main())
