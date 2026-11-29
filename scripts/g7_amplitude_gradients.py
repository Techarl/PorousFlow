"""Measure unclipped per-case pressure-loss gradients at archived or initialized weights."""

import argparse
from collections import Counter

import json

import numpy as np
import pandas as pd
import torch

from g6_models import ROOT, json_save, load_predictor, sha
from g7_models import Fixture, Predictor, loss_for
from g7_training_data import read, train_scales


def main(native=False, initial=False):
    if native:
        from g6_models_train import tensor_state_sha
        from g7_native_data import selected_split

        seal = json.loads(
            (ROOT / "reports/g7_models/native/selection.json").read_bytes()
        )
        m = next(
            m for m in seal["members"] if m["recipe"] == "fill_drop" and m["seed"] == 42
        )
        split = selected_split(seal, "data/metadata/g7_split.json")
        tr = read("native", {"train"}, split_path=split)
        path = ROOT / m["checkpoint"]
        if sha(path) != m["weights_sha256"]:
            raise ValueError("Native weights changed")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        torch.manual_seed(42)
        model = Predictor("fill_drop", 128)
        if initial:
            if tensor_state_sha(model) != m["initial_sha256"]:
                raise ValueError(
                    "Initialization differs from the actual native training run"
                )
        else:
            model.load_state_dict(checkpoint["state"])
        model.eval()
        scale = checkpoint["scale"]
        fix = Fixture(128)
    else:
        seal = json.loads((ROOT / "reports/g6_models/selection.json").read_bytes())
        m = next(
            m
            for m in seal["members"]
            if m["model"] == "fno_fill_engineering" and m["seed"] == 42
        )
        path = ROOT / m["checkpoint"]
        if sha(path) != m["weights_sha256"]:
            raise ValueError("G6 weight digest mismatch")
        tr = read("g6_diagnostic", {"train"})
        fix = Fixture(32)
        model, scale = load_predictor(path, "cpu")
    scales = train_scales(tr, fix, equal_groups=native)
    if scale != scales["scale"]:
        raise ValueError("Pressure scales differ")
    # Measure actual parameter gradients at precisely one point in weight space; each
    # sample weight is a training-label constant so the mixed gradient scales exactly.
    gradients = []
    stats = []
    for i, r in enumerate(tr.records):
        p = tr.p[i : i + 1] / scale
        active = tr.active[i : i + 1]
        pred = model(tr.x[i : i + 1])
        loss = loss_for("fill_drop", fix, pred, p, active, scales)
        grad = torch.autograd.grad(loss, tuple(model.parameters()))
        v = torch.cat(
            [(torch.view_as_real(x) if x.is_complex() else x).flatten() for x in grad]
        )
        gradients.append(v.detach())
        amp = float(fix.drop(p))
        w = 0.5 * (1 + (scales["drop_median"] / max(amp, scales["mix_floor"])) ** 2)
        stats.append(
            {
                "sample_id": r["sample_id"],
                "group_id": r["group_id"],
                "drop": amp * scale,
                "amplitude_tertile": int(np.searchsorted(scales["tertiles"], amp)),
                "multiplier": w,
                "absolute_loss": float(loss.detach()),
                "mixed_loss": float(loss.detach()) * w,
            }
        )
    df = pd.DataFrame(stats)
    group_sizes = Counter(df.group_id)
    exposures = np.array([1 / group_sizes[g] if native else 1 for g in df.group_id])
    df["exposure_weight"] = exposures
    G = torch.stack(gradients)
    for name, weights in [
        ("absolute", np.ones(len(df))),
        ("mixed", df.multiplier.to_numpy()),
    ]:
        weights = weights * exposures
        w = torch.from_numpy(weights.astype("f4"))
        total = w @ G
        df[name + "_gradient_norm"] = (G.norm(dim=1) * w).numpy()
        df[name + "_aligned_share"] = (w * (G @ total) / total.square().sum()).numpy()
    out = ROOT / "reports/g7_models"
    out = out / "native" if native else out
    out.mkdir(exist_ok=True, parents=True)
    stem = "amplitude_gradients_init" if initial else "amplitude_gradients"
    df.to_csv(out / (stem + ".csv"), index=False)
    data = {}
    for typ in ["absolute", "mixed"]:
        n = df[typ + "_gradient_norm"]
        data[typ] = [
            {
                "tertile": int(i),
                "n": len(g),
                "gradient_norm_share": float(g[typ + "_gradient_norm"].sum() / n.sum()),
                "aligned_share": float(g[typ + "_aligned_share"].sum()),
                "loss_share": float(
                    (g[typ + "_loss"] * g.exposure_weight).sum()
                    / (df[typ + "_loss"] * df.exposure_weight).sum()
                ),
            }
            for i, g in df.groupby("amplitude_tertile")
        ]
    json_save(
        out / (stem + ".json"),
        {
            "checkpoint": m["checkpoint"],
            "weight_sha": m["initial_sha256"] if initial else m["weights_sha256"],
            "weight_state": "actual initialization"
            if initial
            else "selected checkpoint",
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "train_cases": len(df),
            "readout": "Per-case unclipped parameter gradient at the indicated weight state; native gradient sums assign equal total exposure to each group. Aligned shares project onto the summed gradient, retain signs and sum to 1. Local diagnostic before Adam updates.",
            "groups": data,
            "train_scales": scales,
        },
    )
    print(data)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    cli.add_argument("--initial", action="store_true")
    args = cli.parse_args()
    if args.initial and not args.native:
        cli.error("--initial currently requires --native")
    main(args.native, args.initial)
