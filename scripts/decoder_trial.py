"""Paired decoder trial on the official smooth split. Run from the repository root."""

import argparse
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from smoke import REV, ROOT, revision
from torch import nn
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, Dataset, Subset

matplotlib.use("Agg")
from matplotlib import pyplot as plt


class Sandstone(Dataset):
    def __init__(self, file):
        self.file = Path(file)
        self.handle = None
        with h5py.File(file, "r") as f:
            self.size = len(f["name"])
            self.bounds = f["bounds"][:].tolist()
            if f["input/fill"].shape != f["output/p"].shape or f["output/p"].shape != (
                self.size,
                1,
                320,
                256,
            ):
                raise ValueError("Unaligned release arrays")

    def __len__(self):
        return self.size

    def __getitem__(self, row):
        if self.handle is None:
            self.handle = h5py.File(self.file, "r")
        return tuple(
            torch.from_numpy(self.handle[k][row]) for k in ("input/fill", "output/p")
        )


def weights(fill):
    result = 0.1 + 0.8 * (1 - fill)
    result[:, :, :12] = 1
    return result


def check_fields(pred, target, weight):
    if (
        pred.shape != target.shape
        or weight.shape != target.shape
        or target.ndim != 4
        or target.shape[1] != 1
    ):
        raise ValueError(
            f"Expected aligned scalar fields, got {pred.shape}, {target.shape}, {weight.shape}"
        )


def field_loss(pred, target, weight):
    check_fields(pred, target, weight)
    return ((pred - target).square() * weight).sum() / weight.sum()


def lattice_density(encoded, bounds):
    _, _, exponent, low, high = bounds
    return encoded.clamp_min(0).pow(1 / exponent) * (high - low) + low


class ChannelZero(nn.Module):
    def forward(self, x):
        return x[:, :1]


def build(protocol, modes=(8, 8), layers=2):
    if protocol in ("M", "X"):
        from unet import Coordinates, MatchedUNet, UNet

        return nn.Sequential(
            Coordinates(), MatchedUNet() if protocol == "M" else UNet(inputs=3)
        )
    if protocol == "U":
        from unet import UNet

        return UNet()
    # Upstream constructs a default SIREN at import time, consuming random draws.
    with torch.random.fork_rng(devices=[]):
        from models.feedForward import FeedForwardBlock
        from models.fno import FNOArch

    head = FeedForwardBlock(
        dims=2,
        fno_layer_size=32,
        num_blocks=2,
        factor=4,
        activation_fn=None,
        use_weight_norm=True,
    )
    model = FNOArch(
        dimension=2,
        nr_fno_layers=layers,
        fno_modes=list(modes),
        padding=8,
        coord_features=True,
        weight_norm=True,
        decoder_net=head,
    )
    if protocol == "A":
        return nn.Sequential(model, ChannelZero())
    if protocol == "B":
        return nn.Sequential(model, nn.Conv2d(32, 1, 1))
    if protocol != "C":
        raise ValueError(protocol)
    original = head.blocks[-1][0]
    single = weight_norm(nn.Conv2d(128, 1, 1))
    with torch.no_grad():
        for (_, dst), (_, src) in zip(
            single.named_parameters(), original.named_parameters(), strict=True
        ):
            dst.copy_(src[:1])
    head.blocks[-1][0] = single
    return model


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    total = torch.zeros(5, device="cuda", dtype=torch.float64)
    count = 0
    pixels = 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        pred = model(x)
        weight = weights(x)
        check_fields(pred, y, weight)
        err = (pred - y).double()
        total += torch.stack(
            (
                err.abs().sum(),
                err.square().sum(),
                (err.flatten(1).norm(dim=1) / y.double().flatten(1).norm(dim=1)).sum(),
                (err.square() * weight).sum(),
                weight.sum(),
            )
        )
        count += len(y)
        pixels += y.numel()
    absolute, squared, relative, weighted, mass = total.tolist()
    metrics = {
        "mae": absolute / pixels,
        "rmse": math.sqrt(squared / pixels),
        "rel_l2": relative / count,
        "weighted_mse": weighted / mass,
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ArithmeticError(f"Nonfinite validation {metrics}")
    return metrics


def checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def run(args):
    upstream = args.upstream.resolve()
    if revision(upstream) != REV:
        raise RuntimeError("Unexpected upstream revision")
    sys.path.insert(0, str(upstream / "permFNO"))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train = Sandstone(ROOT / f"data/raw/{args.family}_train_2D.h5")
    val = Sandstone(ROOT / f"data/raw/{args.family}_validation_2D.h5")
    rng = np.random.default_rng(20261128)
    if not 1 <= args.rows <= len(train) or args.epochs < 1:
        raise ValueError("Invalid training budget")
    chosen = rng.permutation(len(train))[: args.rows]
    selection = None
    if args.split_manifest:
        selection = json.loads(args.split_manifest.read_text())
        if selection["source"] != train.file.name:
            raise ValueError("Split manifest source mismatch")
        chosen = np.asarray(selection["train_rows"])
    folder = args.resume or ROOT / "artifacts" / ("decoder-" + uuid.uuid4().hex[:10])
    folder.mkdir(parents=True, exist_ok=bool(args.resume))
    config = {
        "code": revision(ROOT),
        "upstream": REV,
        "dataset": "29m6gyhy2r v2",
        "train": train.file.name,
        "validation": val.file.name,
        "train_rows": chosen.tolist(),
        "validation_rows": len(val),
        "bounds": train.bounds,
        "seeds": args.seeds,
        "models": args.models,
        "epochs": args.epochs,
        "batch": args.batch,
        "modes": args.modes,
        "width": 32,
        "layers": args.layers,
        "padding": 8,
        "lr": args.lr,
        "decay": 0.0001,
        "clip_value": 0.1,
        "schedule": args.schedule,
        "dtype": "FP32",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    if selection:
        config.update(
            validation=train.file.name,
            validation_rows=len(selection["heldout_rows"]),
            heldout_rows=selection["heldout_rows"],
            split_seed=selection["seed"],
        )
        val = Subset(train, selection["heldout_rows"])
    manifest = folder / "config.json"
    if args.resume:
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Run configuration or revision changed")
    else:
        manifest.write_text(json.dumps(config, indent=2))
    print(folder, flush=True)
    valid = DataLoader(val, batch_size=args.batch)
    for seed in config["seeds"]:
        for protocol in args.models:
            dest = folder / f"{protocol}-{seed}"
            dest.mkdir(exist_ok=True)
            torch.manual_seed(seed)
            model = build(protocol, args.modes, args.layers).cuda()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config["lr"], weight_decay=config["decay"]
            )
            (dest / "model.txt").write_text(
                str(model)
                + "\nparameters="
                + str(sum(p.numel() for p in model.parameters()))
            )
            latest = dest / "latest.pt"
            history = []
            if latest.exists():
                state = torch.load(latest, weights_only=True)
                history = state["history"]
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                del state
            if not history:
                history.append(dict(epoch=0, **evaluate(model, valid)))
            for epoch in range(history[-1]["epoch"] + 1, config["epochs"] + 1):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                order = np.random.default_rng(seed + 1000 * epoch).permutation(chosen)
                batches = DataLoader(
                    Subset(train, order.tolist()), batch_size=config["batch"]
                )
                model.train()
                numerator = denominator = 0.0
                for batch_index, (x, y) in enumerate(batches):
                    if args.schedule == "thesis":
                        step = (epoch - 1) * len(batches) + batch_index
                        warmup = 2 * len(batches)
                        progress = max(0, step - warmup) / max(
                            1, args.epochs * len(batches) - warmup - 1
                        )
                        multiplier = (
                            step / warmup
                            if step < warmup
                            else 0.05 + 0.475 * (1 + math.cos(math.pi * progress))
                        )
                        optimizer.param_groups[0]["lr"] = args.lr * multiplier
                    x, y = x.cuda(), y.cuda()
                    optimizer.zero_grad(set_to_none=True)
                    weight = weights(x)
                    loss = field_loss(model(x), y, weight)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf"), error_if_nonfinite=True
                    )
                    torch.nn.utils.clip_grad_value_(
                        model.parameters(), config["clip_value"]
                    )
                    optimizer.step()
                    mass = weight.sum().item()
                    numerator += loss.item() * mass
                    denominator += mass
                metrics = evaluate(model, valid)
                torch.cuda.synchronize()
                row = dict(
                    epoch=epoch,
                    train_weighted_mse=numerator / denominator,
                    **metrics,
                    last_lr=optimizer.param_groups[0]["lr"],
                    last_grad_norm=grad.item(),
                    seconds=time.perf_counter() - start,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                )
                history.append(row)
                payload = {
                    "config": config,
                    "protocol": protocol,
                    "seed": seed,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                }
                if row["weighted_mse"] == min(r["weighted_mse"] for r in history[1:]):
                    checkpoint(dest / "best.pt", payload)
                checkpoint(latest, payload)
                print(seed, protocol, row, flush=True)
            (dest / "history.json").write_text(json.dumps(history, indent=2))
            x, y = val[0]
            with torch.inference_mode():
                prediction = model.eval()(x[None].cuda()).cpu()[0]
            fields = [a[0].numpy() for a in (x, y, prediction, prediction - y)]
            np.savez_compressed(
                dest / "validation_row0.npz",
                fill=fields[0],
                target=fields[1],
                prediction=fields[2],
                residual=fields[3],
            )
            fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
            for ax, a, title in zip(
                axes, fields, ["Fill", "Encoded target", "Prediction", "Residual"]
            ):
                scale = (
                    {"vmin": 0, "vmax": 1}
                    if title != "Residual"
                    else {"cmap": "coolwarm", "vmin": -1, "vmax": 1}
                )
                image = ax.imshow(a.T, origin="lower", **scale)
                ax.set_title(title)
                ax.set_axis_off()
                fig.colorbar(image, ax=ax, shrink=0.65)
            fig.savefig(dest / "validation_row0.png")
            plt.close(fig)
            del model, optimizer
            if "payload" in locals():
                del payload
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=list("ABCUMX"), default=list("ABC")
    )
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--modes", nargs=2, type=int, default=[8, 8])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--family", choices=["smooth", "rough"], default="smooth")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument(
        "--schedule", choices=["constant", "thesis"], default="constant"
    )
    run(parser.parse_args())
