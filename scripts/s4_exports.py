"""Export registered pilot/official predictions and publish portable evidence."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from s4_infer import run_export
from s4_register import REGISTRY, read
from smoke import ROOT


def collect(destination, device):
    destination.mkdir(parents=True, exist_ok=True)
    paths = {}
    for data in ("adam_pilot_dataset", "s4_smooth"):
        for family in ("standard", "compact"):
            for seed in (42, 43, 44):
                model = f"{family}-{seed}"
                key = data + "/" + model
                out = destination / data / model
                out.parent.mkdir(exist_ok=True)
                run_export(
                    REGISTRY / (model + ".json"),
                    ROOT / "data/metadata" / (data + ".json"),
                    out,
                    device=device,
                    resume=True,
                )
                paths[key] = out.resolve().relative_to(ROOT).as_posix()
                print(key, flush=True)
    (destination / "exports.json").write_text(json.dumps(paths, indent=2))
    return paths


def publish(destination, ensemble, repeat):
    """Copy only portable, finite sized metric artifacts from immutable local runs."""
    target = ROOT / "reports/sprint4"
    target.mkdir(exist_ok=True)
    paths = read(destination / "exports.json")
    sources = []
    for name in ("standard.parquet", "compact.parquet", "summary.json"):
        sources.append((ensemble / name, target / name))
    all_rows = []
    for key, path in paths.items():
        folder = ROOT / path
        sources.append(
            (folder / "summary.json", target / (key.replace("/", "-") + ".json"))
        )
        if key.startswith("adam_pilot_dataset/"):
            df = pd.read_parquet(folder / "index.parquet")
            if (
                df.evaluation_status.ne("geometry_only").any()
                or "raw_encoded_rmse" in df
            ):
                raise ValueError("Unexpected ground truth for external geometries")
            all_rows.append(df.assign(model=key.split("/")[1]))
    for src, dst in sources:
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise FileExistsError(dst)
        if not dst.exists():
            shutil.copyfile(src, dst)
    m = pd.DataFrame(read(ROOT / "reports/adam_pilot_rows.json")["samples"])
    fields = [
        "h5_row",
        "parent_id",
        "folder",
        "native_connected_x",
        "model_core_connected_x",
        "pore_fraction",
    ]
    external = (
        pd.concat(all_rows, ignore_index=True)
        .drop(columns=["parent_id", "folder"], errors="ignore")
        .merge(m[fields], left_on="row", right_on="h5_row", validate="many_to_one")
    )
    external.to_parquet(target / "pilot_predictions.parquet", index=False)
    idx = read(ROOT / "reports/sprint4_index.json")
    idx.update(
        exports=paths,
        ensemble_folder=ensemble.relative_to(ROOT).as_posix(),
        repeat=repeat,
        official_tables=[
            "reports/sprint4/standard.parquet",
            "reports/sprint4/compact.parquet",
        ],
        ensemble_summary="reports/sprint4/summary.json",
        pilot_predictions="reports/sprint4/pilot_predictions.parquet",
        models=[
            p.relative_to(ROOT).as_posix() for p in sorted(REGISTRY.glob("*.json"))
        ],
    )
    (ROOT / "reports/sprint4_index.json").write_text(json.dumps(idx, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--publish-ensemble", type=Path)
    p.add_argument("--repeat", default="decoder-603fb06c56")
    args = p.parse_args()
    destination = args.destination.resolve()
    if args.publish_ensemble:
        publish(destination, args.publish_ensemble.resolve(), args.repeat)
    else:
        collect(destination, args.device)
