"""Score nested fits on identical development rows/floors and measure paired uncertainty."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from g6_models import ROOT, json_save, sha
from g7_models import Fixture, Predictor
from g7_training_data import locations, read, train_scales


def evaluate_curve(domain, members, tr, dev):
    fix = Fixture(tr.p.shape[-1])
    common = train_scales(tr, fix)
    floor = common["eval_floor"] * common["scale"]
    cuts = np.array(common["tertiles"]) * common["scale"]
    truth = dev.p.numpy().astype("f8")
    active = dev.active.numpy()[:, fix.core]
    core = truth[:, fix.core]
    drop = fix.drop(dev.p.double()).numpy()
    true_rms = np.sqrt((core**2 * active).sum((1, 2)) / active.sum((1, 2)))
    rows = []
    for m in members:
        path = ROOT / m["checkpoint"]
        if sha(path) != m["weights_sha256"]:
            raise ValueError("Wrong curve weights")
        wt = torch.load(path, map_location="cpu", weights_only=True)
        net = Predictor(m["recipe"], fix.height).eval()
        net.load_state_dict(wt["state"])
        with torch.inference_mode():
            pred = torch.cat([net(x) * wt["scale"] for x in dev.x.split(4)]).double()
            d_hat = fix.drop(pred).numpy()
            err = pred.numpy()[:, fix.core] - core
        rmse = np.sqrt((err**2 * active).sum((1, 2)) / active.sum((1, 2)))
        mae = abs(d_hat - drop)
        for i, r in enumerate(dev.records):
            rows.append(
                {
                    "sample_id": r["sample_id"],
                    "group_id": r["group_id"],
                    "amplitude_bin": int(np.searchsorted(cuts, abs(drop[i]))),
                    "n_train": m["train_n"],
                    "seed": m["seed"],
                    "core_rmse": rmse[i],
                    "drop_abs": mae[i],
                    "core_rel": rmse[i] / max(true_rms[i], floor),
                    "drop_rel": mae[i] / max(abs(drop[i]), floor),
                }
            )
    return pd.DataFrame(rows), common


def score(rows):
    return {
        "absolute": float((rows.core_rmse + rows.drop_abs).mean()),
        "balanced": float(
            (rows.core_rel + rows.drop_rel).groupby(rows.amplitude_bin).mean().mean()
        ),
        "core_rmse": float(rows.core_rmse.mean()),
        "drop_mae": float(rows.drop_abs.mean()),
        "core_rel": float(rows.core_rel.mean()),
        "drop_rel": float(rows.drop_rel.mean()),
    }


def contrast_summary(rows):
    sizes = sorted(rows.n_train.unique())
    scores = {int(n): score(rows[rows.n_train == n]) for n in sizes}
    a = scores[sizes[-2]]
    b = scores[sizes[-1]]
    return {
        "scores": scores,
        "full_over_two_thirds_absolute": b["absolute"] / a["absolute"],
        "full_over_two_thirds_balanced": b["balanced"] / a["balanced"],
        "trigger": bool(
            b["absolute"] <= 1.1 * a["absolute"]
            and b["balanced"] <= 0.97 * a["balanced"]
        ),
    }


def paired_intervals(rows):
    # Bootstrap documented geometry groups. Preserve existing amplitude bins and require all
    # observed strata in each draw so the target score stays identical to the point estimate.
    sizes = sorted(rows.n_train.unique())[-2:]
    a, b = [rows[rows.n_train == s].sort_values("sample_id") for s in sizes]
    if not np.array_equal(a.sample_id, b.sample_id):
        raise ValueError("Unpaired development ids")
    _, g = np.unique(a.group_id, return_inverse=True)
    bin_id = a.amplitude_bin.to_numpy()
    strata = np.unique(bin_id)
    rand = np.random.default_rng(7201)
    idx = rand.integers(0, g.max() + 1, (5000, g.max() + 1))
    counts = np.stack([(idx == i).sum(1) for i in range(g.max() + 1)], axis=1)[:, g]
    bal = (b.core_rel.to_numpy() + b.drop_rel.to_numpy()) - (
        a.core_rel.to_numpy() + a.drop_rel.to_numpy()
    )
    absdiff = (b.core_rmse.to_numpy() + b.drop_abs.to_numpy()) - (
        a.core_rmse.to_numpy() + a.drop_abs.to_numpy()
    )
    valid = np.logical_and.reduce([counts[:, bin_id == k].sum(1) > 0 for k in strata])
    counts = counts[valid]
    balanced = np.mean(
        [
            (counts[:, bin_id == k] @ bal[bin_id == k]) / counts[:, bin_id == k].sum(1)
            for k in strata
        ],
        axis=0,
    )
    absolute = (counts @ absdiff) / counts.sum(1)
    return {
        "accepted_draws": len(counts),
        "delta_balanced_ci95": np.quantile(balanced, [0.025, 0.975]).tolist(),
        "delta_absolute_ci95": np.quantile(absolute, [0.025, 0.975]).tolist(),
    }


def save_curve(domain, members, tr, dev, name="learning_curve"):
    _, dest, _ = locations(domain)
    dest.mkdir(parents=True, exist_ok=True)
    rows, common = evaluate_curve(domain, members, tr, dev)
    rows.to_csv(dest / (name + ".csv"), index=False)
    result = contrast_summary(rows)
    result.update(train_full_scales=common, seed=42, **paired_intervals(rows))
    json_save(dest / (name + ".json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["g6_diagnostic", "native"])
    domain = parser.parse_args().domain
    torch.set_num_threads(2)
    _, report, _ = locations(domain)
    seal = json.loads((report / "selection.json").read_bytes())
    final = next(
        m for m in seal["members"] if m["recipe"] == "fill_mixed" and m["seed"] == 42
    )
    result = save_curve(
        domain,
        [*seal["learning_curve"], final],
        read(domain, {"train"}),
        read(domain, {"dev"}),
    )
    print(result)
