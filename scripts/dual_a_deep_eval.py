"""Replay final single-domain seed-42 models on the two official validation files."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from decoder_trial import REV, ROOT, build, revision
from dual_a_cpu import field_scores, pressure
from torch.nn import functional as F

# Same nominal five epochs, compact architecture, no selection on these replays.
RUNS = {
    "smooth_fno": ("decoder-32ac26ba86", "C", "smooth"),
    "rough_fno": ("decoder-506a9ef491", "C", "rough"),
    "smooth_unet": ("decoder-a3b6ffde2a", "U", "smooth"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(rows):
    def values(key):
        return np.array([r[key] for r in rows])

    return {
        "samples": len(rows),
        "groups": len({r["group"] for r in rows}),
        "pooled_fluid_rmse": np.sqrt(
            (values("fluid_rmse") ** 2 * values("fluid_weight")).sum()
            / values("fluid_weight").sum()
        ),
        "mean_fluid_rmse": values("fluid_rmse").mean(),
        "mean_fluid_rel_l2": values("fluid_relative_l2").mean(),
        "p90_fluid_rel_l2": np.quantile(values("fluid_relative_l2"), 0.9),
        "drop_mae": values("drop_abs_error").mean(),
        "target_domain_encoded_rmse": np.sqrt((values("encoded_rmse") ** 2).mean()),
        "historical_raw_encoded_rmse": (
            None
            if rows[0]["raw_encoded_mse"] is None
            else np.sqrt(values("raw_encoded_mse").mean())
        ),
        "cpu_median_forward_ms": np.median(values("forward_ms")),
    }


def load_historical(source, key):
    folder, kind, domain = RUNS[key]
    path = source / "artifacts" / folder / (kind + "-42") / "latest.pt"
    archive = ROOT / "reports/dual_a_deep/weights" / (key + ".pt")
    bundle = torch.load(archive, map_location="cpu", weights_only=True)
    if path.exists() and digest(path) != bundle["original_checkpoint_sha256"]:
        raise ValueError(
            "Original historical checkpoint differs from its frozen inference copy"
        )
    cfg = bundle["config"]
    count = {"smooth": 798, "rough": 513}[domain]
    if sorted(cfg["train_rows"]) != list(range(count)) or cfg["upstream"] != REV:
        raise ValueError("Unexpected historical train split or upstream revision")
    model = build(kind, cfg["modes"], cfg["layers"]).eval()
    model.load_state_dict(bundle["model"])
    info = {
        "original_checkpoint": f"artifacts/{folder}/{kind}-42/latest.pt",
        "original_checkpoint_sha256": bundle["original_checkpoint_sha256"],
        "inference_bundle_sha256": digest(archive),
        "train_domain": domain,
        "train_rows": count,
        "epochs": cfg["epochs"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_tensor_bytes": sum(p.nbytes for p in model.state_dict().values()),
        "historical_train_eval_seconds": bundle["historical_train_eval_seconds"],
        "train_bounds": cfg["bounds"],
    }
    return model, info


@torch.inference_mode()
def evaluate(model, data, train_bounds, native, groups):
    rows = []
    bounds = data["bounds"][:]
    for i, name in enumerate(data["name"].asstr()[:]):
        fill = data["input/fill"][i, 0]
        x = torch.from_numpy(fill)[None, None]
        if not native:
            x = F.interpolate(F.avg_pool2d(x, 4), size=x.shape[-2:], mode="nearest")
        t0 = time.perf_counter()
        raw = model(x)[0, 0].numpy().astype(np.float64)
        ms = 1000 * (time.perf_counter() - t0)
        ref_z = data["output/p"][i, 0].astype(np.float64)
        metrics = field_scores(pressure(raw, train_bounds), ref_z, fill, bounds)
        raw_mse = (
            np.mean((raw - ref_z) ** 2)
            if np.array_equal(train_bounds, bounds)
            else None
        )
        rows.append(
            dict(
                row=i,
                name=name,
                group=groups[i],
                **metrics,
                fluid_weight=np.sum(1 - fill, dtype=np.float64),
                raw_encoded_mse=raw_mse,
                forward_ms=ms,
                raw_outside_fraction=np.mean((raw < 0) | (raw > 1)),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "repo")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    args = parser.parse_args()
    if revision(args.upstream) != REV:
        raise ValueError("Pinned upstream code required")
    sys.path.insert(0, str(args.upstream / "permFNO"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = ROOT / "reports/dual_a_deep"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/metadata/mendeley-v2.json").read_bytes())
    data_dir = args.source / "data/raw"
    val_paths = {d: data_dir / (d + "_validation_2D.h5") for d in ("smooth", "rough")}
    hashes = {d: digest(p) for d, p in val_paths.items()}
    for d, path in val_paths.items():
        if hashes[d] != next(
            r["sha256"] for r in manifest if r["filename"] == path.name
        ):
            raise ValueError(f"Validation hash mismatch: {d}")
    with (ROOT / "reports/dual_a_cpu/manifest.csv").open(
        encoding="utf8", newline=""
    ) as stream:
        groups = {
            (r["domain"], int(r["row"])): r["group"]
            for r in csv.DictReader(stream)
            if r["group_split"] == "official_validation"
        }
    all_rows = []
    info = {
        "torch": str(torch.__version__),
        "cpu_threads": 1,
        "upstream": REV,
        "validation_sha256": hashes,
        "models": {},
        "metrics": {},
    }
    for key in RUNS:
        model, meta = load_historical(args.source, key)
        info["models"][key] = meta
        for domain, file in val_paths.items():
            with h5py.File(file) as data:
                for native in (True, False):
                    scheme = "native" if native else "project4"
                    rows = evaluate(
                        model,
                        data,
                        meta["train_bounds"],
                        native,
                        [groups[domain, i] for i in range(len(data["name"]))],
                    )
                    all_rows.extend(
                        dict(model=key, domain=domain, geometry=scheme, **r)
                        for r in rows
                    )
                    label = f"{key}/{domain}/{scheme}"
                    info["metrics"][label] = summarize(rows)
                    print(label, info["metrics"][label], flush=True)
    with (out / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    (out / "metrics.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
