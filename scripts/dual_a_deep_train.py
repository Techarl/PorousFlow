"""Standalone worker for the primary G7 scheduler's metered, serialized GPU dispatch."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from decoder_trial import REV, ROOT, revision
from dual_a_cpu import field_scores, pressure
from dual_a_deep_eval import digest
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch.utils.data import DataLoader, Dataset
from unet import Coordinates, UNet

SEED = 42
PRESSURE_SCALE = 0.01  # Fixed conditioning constant in lattice gauge-pressure units.
JOB = "dual-a-native-s42"
FINAL_STEPS = 1640  # Five complete passes through 1,311 examples at batch size four.


def make_model(kind):
    if kind == "unet":
        return nn.Sequential(Coordinates(), UNet(inputs=4))
    from models.fno import FNO2DEncoder

    return nn.Sequential(
        FNO2DEncoder(
            in_channels=2,
            nr_fno_layers=2,
            fno_layer_size=32,
            fno_modes=[8, 8],
            padding=8,
            coord_features=True,
            use_weight_norm=True,
        ),
        nn.Conv2d(32, 128, 1),
        nn.GELU(),
        nn.Conv2d(128, 1, 1),
    )


class Fields(Dataset):
    def __init__(self, rows, files, with_sdf):
        self.rows, self.files = rows, files
        self.with_sdf, self.distances = with_sdf, {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        h, ix = self.files[row["file"]], int(row["row"])
        fill = h["input/fill"][ix, 0]
        ref_z = h["output/p"][ix, 0]
        bounds = h["bounds"][:]
        if self.with_sdf and i not in self.distances:
            solid = np.pad(fill >= 0.5, ((0, 0), (1, 1)), constant_values=True)
            signed = (distance_transform_edt(~solid) - distance_transform_edt(solid))[
                :, 1:-1
            ]
            self.distances[i] = (signed / 256).astype(np.float32)
        aux = self.distances[i] if self.with_sdf else np.zeros_like(fill)
        x = torch.from_numpy(np.stack([fill, aux]))
        y = torch.from_numpy(
            (pressure(ref_z, bounds) / PRESSURE_SCALE).astype(np.float32)
        )[None]
        return x, y


def fit(kind, dataset, steps, lr, device):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    model = make_model(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        dataset, shuffle=True, generator=rng, batch_size=4, num_workers=0
    )
    step, trace = 0, []
    while step < steps:
        summed_loss, batches = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            weight = 1 - x[:, :1]
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(x) - y).square() * weight).sum() / weight.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            summed_loss += loss.detach().item()
            step += 1
            batches += 1
            if step == steps:
                break
        trace.append({"step": step, "mean_batch_loss": summed_loss / batches})
    return model.eval(), {
        "steps": steps,
        "lr": lr,
        "trace": trace,
        "train_rows": len(dataset),
        "seconds": time.perf_counter() - start,
    }


@torch.inference_mode()
def evaluate(model, dataset, device):
    rows = []
    for i, row in enumerate(dataset.rows):
        x, _ = dataset[i]
        h, ix = dataset.files[row["file"]], int(row["row"])
        x = x[None].to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        p = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - tic) * 1000
        pred = p[0, 0].cpu().numpy().astype(np.float64) * PRESSURE_SCALE
        metrics = field_scores(
            pred, h["output/p"][ix, 0], h["input/fill"][ix, 0], h["bounds"][:]
        )
        rows.append(
            dict(
                domain=row["domain"],
                split=row["group_split"],
                group=row["group"],
                row=ix,
                forward_ms=ms,
                **metrics,
            )
        )
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def execute(files, rows, out, device):
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["group_split"] == "official_validation"]
    if (
        len(train) != 1311
        or len(valid) != 157
        or {r["group"] for r in train} & {r["group"] for r in valid}
    ):
        raise ValueError("Unexpected train/evaluation membership")
    inner = [r for r in train if r["group_split"] == "internal_train"]
    dev = [r for r in train if r["group_split"] == "internal_dev"]
    if not inner or not dev or {r["group"] for r in inner} & {r["group"] for r in dev}:
        raise ValueError("Group split failure")
    trials = []
    for lr in (1e-3, 3e-4):
        model, summary = fit("unet", Fields(inner, files, False), 500, lr, device)
        values = evaluate(model, Fields(dev, files, False), device)
        write_csv(out / f"tuning-{lr}.csv", values)
        summary["dev_rmse"] = float(np.mean([r["fluid_rmse"] for r in values]))
        trials.append(summary)
        del model
    cnn_lr = min(trials, key=lambda r: r["dev_rmse"])["lr"]
    (out / "cnn_tuning.json").write_text(json.dumps(trials, indent=2, allow_nan=False))
    for label, kind, scope, with_sdf in [
        ("smooth_fill", "fno", "smooth", False),
        ("combined_fill", "fno", "all", False),
        ("combined_fill_sdf", "fno", "all", True),
        ("combined_unet", "unet", "all", False),
    ]:
        members = [r for r in train if scope == "all" or r["domain"] == scope]
        lr = cnn_lr if kind == "unet" else 1e-3
        model, summary = fit(
            kind, Fields(members, files, with_sdf), FINAL_STEPS, lr, device
        )
        predictions = evaluate(model, Fields(valid, files, with_sdf), device)
        checkpoint = out / (label + ".pt")
        torch.save(
            {
                "model": model.state_dict(),
                "kind": kind,
                "with_sdf": with_sdf,
                "scale": PRESSURE_SCALE,
                "seed": SEED,
            },
            checkpoint,
        )
        summary.update(
            checkpoint_sha256=digest(checkpoint),
            parameters=sum(p.numel() for p in model.parameters()),
            state_tensor_bytes=sum(p.nbytes for p in model.state_dict().values()),
        )
        write_csv(out / (label + ".csv"), predictions)
        (out / (label + ".json")).write_text(
            json.dumps(summary, indent=2, allow_nan=False)
        )
        print(label, summary["seconds"], flush=True)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "repo")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument(
        "--check-cpu",
        action="store_true",
        help="Check one forward pass per architecture",
    )
    args = parser.parse_args()
    if revision(args.upstream) != REV:
        raise ValueError("Pinned upstream required")
    sys.path.insert(0, str(args.upstream / "permFNO"))
    torch.set_num_threads(1)
    if args.check_cpu:
        with torch.no_grad():
            sample = torch.zeros(1, 2, 320, 256)
            for kind in ("unet", "fno"):
                pred = make_model(kind)(sample)
                assert pred.shape == (1, 1, 320, 256) and torch.isfinite(pred).all()
        return
    meters = args.source / "artifacts/g7_models/gpu_jobs"
    if not any(
        m.get("status") == "running" and m.get("stage") == "side-g7plus-" + JOB
        for m in (json.loads(p.read_bytes()) for p in meters.glob("*.json"))
    ):
        raise RuntimeError("Run through the primary scheduler and its meter")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = ROOT / "reports/dual_a_cpu/manifest.csv"
    with manifest.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    files, sources = {}, {}
    published = json.loads((ROOT / "data/metadata/mendeley-v2.json").read_bytes())
    out = ROOT / "artifacts/dual_a_deep" / JOB
    try:
        for name in sorted({r["file"] for r in rows}):
            path = args.source / "data/raw" / name
            sources[name] = digest(path)
            if sources[name] != next(
                r["sha256"] for r in published if r["filename"] == name
            ):
                raise ValueError(f"Input hash mismatch: {name}")
            files[name] = h5py.File(path, "r")
        out.mkdir(parents=True, exist_ok=False)
        meta = {
            "sources": sources,
            "manifest_sha256": digest(manifest),
            "upstream": REV,
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
            "seed": SEED,
        }
        (out / "inputs.json").write_text(json.dumps(meta, indent=2))
        execute(files, rows, out, "cuda")
    finally:
        for h in files.values():
            h.close()


if __name__ == "__main__":
    main()
