"""Measure the parameter-gradient distribution under two pressure losses at one frozen G6 fit."""

import json

import numpy as np
import pandas as pd
import torch

from g6_models import ROOT, json_save, load_predictor, sha
from g7_models import Fixture, loss_for
from g7_training_data import read, train_scales


def main():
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
    scales = train_scales(tr, fix)
    model, scale = load_predictor(path, "cpu")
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
    G = torch.stack(gradients)
    for name, weights in [
        ("absolute", np.ones(len(df))),
        ("mixed", df.multiplier.to_numpy()),
    ]:
        w = torch.from_numpy(weights.astype("f4"))
        total = w @ G
        df[name + "_gradient_norm"] = (G.norm(dim=1) * w).numpy()
        df[name + "_aligned_share"] = (w * (G @ total) / total.square().sum()).numpy()
    out = ROOT / "reports/g7_models"
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / "amplitude_gradients.csv", index=False)
    data = {}
    for typ in ["absolute", "mixed"]:
        n = df[typ + "_gradient_norm"]
        data[typ] = [
            {
                "tertile": int(i),
                "n": len(g),
                "gradient_norm_share": float(g[typ + "_gradient_norm"].sum() / n.sum()),
                "aligned_share": float(g[typ + "_aligned_share"].sum()),
                "loss_share": float(g[typ + "_loss"].sum() / df[typ + "_loss"].sum()),
            }
            for i, g in df.groupby("amplitude_tertile")
        ]
    json_save(
        out / "amplitude_gradients.json",
        {
            "checkpoint": m["checkpoint"],
            "weight_sha": m["weights_sha256"],
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "train_cases": len(df),
            "readout": "Per-case unclipped parameter gradient at the selected G6 engineering seed 42 checkpoint. Aligned shares project onto the summed gradient, retain signs and sum to 1. Local diagnostic before Adam updates.",
            "groups": data,
            "train_scales": scales,
        },
    )
    print(data)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
