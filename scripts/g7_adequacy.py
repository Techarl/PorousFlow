"""Measure longer G6 optimization using the exact registered fitting function and rows."""

import json

import numpy as np
import torch
from g6_models import (
    A,
    B,
    ROOT,
    json_save,
    load_predictor,
    masked_mse_per_row,
    sha,
    tap_drop,
)
import g6_models_train as fit
from g7_gpu import gpu_job


def metrics(row, data):
    path = ROOT / row["checkpoint"]
    if sha(path) != row["weights_sha256"]:
        raise ValueError("Weight digest mismatch")
    model, scale = load_predictor(path, "cuda")
    with torch.inference_mode():
        p = torch.cat([model(x.cuda()).cpu() * scale for x in data.x.split(16)])
    err = p - data.p
    mse = masked_mse_per_row(err[:, A:B], data.active[:, A:B])
    sig = masked_mse_per_row(data.p[:, A:B], data.active[:, A:B]).sqrt()
    dt, dp = tap_drop(data.p), tap_drop(p)
    de = dp - dt
    if (sig <= 0).any() or (dt <= 0).any():
        raise ValueError("Undefined positive signal")
    return {
        "core_rmse": mse.sqrt().mean().item(),
        "core_relative": (mse.sqrt() / sig).mean().item(),
        "drop_mae": de.abs().mean().item(),
        "drop_relative": (de.abs() / dt).mean().item(),
        "drop_bias": de.mean().item(),
        "drop_p90": np.quantile(de.abs().numpy(), 0.9),
        "negative_drop_fraction": (dp < 0).float().mean().item(),
    }


def main():
    original = ROOT / "reports/g6_models"
    seal = json.loads((original / "selection.json").read_bytes())
    base = next(
        m for m in seal["members"] if m["model"] == "fno_fill_base" and m["seed"] == 42
    )
    contract = json.loads((original / "train_contract.json").read_bytes())
    tr, dv = fit.read_split({"train"}), fit.read_split({"dev"})
    if fit.contract_hash(fit.feature_record(tr, dv)) != contract["hash"]:
        raise ValueError("G6 fit inputs changed")
    fit.RUNS = ROOT / "artifacts/g7_models/adequacy"
    t, d = [x.scaled_to(contract["scale"], "cuda") for x in (tr, dv)]
    rows = []
    for length in (100, 200, 400):
        if length == 400 and rows[1]["dev_score"] > 0.97 * base["dev_score"]:
            break
        m = (
            base
            if length == 100
            else fit.fit_one(
                base["model"], 42, 0.002, length, t, d, contract, f"epochs-{length}"
            )
        )
        if m["initial_state_sha256"] != base["initial_state_sha256"]:
            raise ValueError("Unpaired initialization")
        rec = {k: v for k, v in m.items() if k != "trace"}
        rec.update(train=metrics(m, tr), dev=metrics(m, dv))
        if not np.isclose(
            rec["dev"]["core_rmse"] + rec["dev"]["drop_mae"], m["dev_score"], rtol=1e-5
        ):
            raise ValueError("Selection score failed replay")
        rows.append(rec)
    json_save(
        ROOT / "reports/g7_models/adequacy.json",
        {
            "trigger_4x": len(rows) == 3,
            "material_gain": 0.03,
            "labels_read": ["train", "dev"],
            "num_train": len(tr.records),
            "num_dev": len(dv.records),
            "runs": rows,
        },
    )
    print([(m["epochs_run"], m["epoch"], m["dev_score"]) for m in rows], flush=True)


if __name__ == "__main__":
    with gpu_job("adequacy"):
        main()
