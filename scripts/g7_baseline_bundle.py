"""Publish or restore the frozen train-only geometry baselines with verified bytes."""

import argparse
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

from g7_native_data import ROOT, digest, document


def copy_verified(source, target, expected):
    if digest(source) != expected:
        raise ValueError(f"Baseline digest mismatch: {source}")
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Different local weights already present: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            with source.open("rb") as src:
                copyfileobj(src, tmp)
            tmp.close()
            if digest(temp) != expected:
                raise ValueError("Incomplete weight copy")
            try:
                os.link(temp, target)
            except FileExistsError:
                if digest(target) != expected:
                    raise
        finally:
            tmp.close()
            temp.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("pack", "restore"))
    cli.add_argument("--tag", choices=("initial", "expanded"), default="initial")
    opts = cli.parse_args()
    fit = document(ROOT / "reports/g7_native_baselines" / opts.tag / "fit.json")
    data = ROOT / "artifacts/g7_baselines" / opts.tag / "weights.npz"
    if data != ROOT / fit["weights"]:
        raise ValueError("Invalid baseline storage path")
    archive = ROOT / "data/releases/g7" / f"baselines_{opts.tag}.npz"
    src, dest = (data, archive) if opts.action == "pack" else (archive, data)
    copy_verified(src, dest, fit["weights_sha256"])
    print(f"{dest.relative_to(ROOT)} {dest.stat().st_size} bytes {digest(dest)}")


if __name__ == "__main__":
    main()
