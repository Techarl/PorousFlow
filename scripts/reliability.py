"""Held-out error, feature distance and two-model disagreement in encoded space."""

import argparse
import json
import sys
import uuid

import h5py
import numpy as np
import pandas as pd
import torch
from decoder_trial import REV, ROOT, Sandstone, build, revision
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def features(field):
    core = np.asarray(field)[0, 32:-32]
    coarse = core.reshape(4, 64, 4, 64).mean(axis=(1, 3)).ravel()
    edges = [np.abs(np.diff(core, axis=k)).mean() for k in (0, 1)]
    return np.r_[coarse, edges]


def geometric_features(data, rows):
    return np.stack([features(data[i][0]) for i in rows])


def assess(folder):
    config = json.loads((folder / "config.json").read_text())
    train = Sandstone(ROOT / "data/raw" / config["train"])
    valid = Sandstone(ROOT / "data/raw" / config["validation"])
    rows = config.get("heldout_rows", list(range(len(valid))))
    tr = config["train_rows"]
    with h5py.File(train.file, "r") as f:
        train_ids = np.array([f["name"].asstr()[i].split("_")[2] for i in tr])
    models = []
    for seed in config["seeds"]:
        model = build("C", config["modes"], config["layers"]).cuda()
        saved = torch.load(folder / f"C-{seed}" / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        models.append(model.eval())
        del saved
    train_features = geometric_features(train, tr)
    std = train_features.std(axis=0).clip(min=1e-8)
    standardized = (train_features - train_features.mean(axis=0)) / std
    self_dist = cdist(standardized, standardized)
    self_dist[train_ids[:, None] == train_ids[None, :]] = np.inf
    # Equal 4x4 density and interface descriptors can also come from duplicate grids.
    self_dist[self_dist < 1e-8] = np.inf
    threshold = np.quantile(self_dist.min(axis=1), 0.95)
    results = {}
    out = ROOT / "artifacts" / ("reliability-" + uuid.uuid4().hex[:10])
    out.mkdir()
    sets = [("designated", valid, rows)]
    if "heldout_rows" in config:
        official = Sandstone(ROOT / "data/raw/smooth_validation_2D.h5")
        sets.append(("official", official, list(range(len(official)))))
    for label, data, indices in sets:
        val_features = (geometric_features(data, indices) - train_features.mean(axis=0)) / std
        distance = cdist(val_features, standardized).min(axis=1)
        records = []
        with torch.inference_mode(), h5py.File(data.file, "r") as h5:
            for i, d in zip(indices, distance):
                x, y = data[i]
                x, y = x[None].cuda(), y.cuda()
                preds = torch.stack([net(x)[0] for net in models])
                diff = preds.mean(0) - y
                rel = (diff.norm() / y.norm()).item()
                disagreement = preds.std(0, unbiased=False).square().mean().sqrt().item()
                records.append(
                    {
                        "row": i,
                        "name": h5["name"].asstr()[i],
                        "relative_l2": rel,
                        "mae": diff.abs().mean().item(),
                        "mse": diff.square().mean().item(),
                        "disagreement": disagreement,
                        "distance": float(d),
                        "warning": bool(d > threshold),
                    }
                )
        frame = pd.DataFrame(records)
        frame.to_parquet(out / f"{label}.parquet", index=False)
        warnings = frame.warning
        summary = {
            "rows": len(frame),
            "mae": frame.mae.mean(),
            "rmse": np.sqrt(frame.mse.mean()),
            "rel_l2": frame.relative_l2.mean(),
            "flagged": int(warnings.sum()),
            "flagged_rel_l2": frame.relative_l2[warnings].mean() if warnings.any() else None,
            "unflagged_rel_l2": frame.relative_l2[~warnings].mean() if (~warnings).any() else None,
        }
        for key in ("distance", "disagreement"):
            if frame[key].nunique() > 1:
                summary[key + "_spearman_vs_rel_l2"] = float(
                    spearmanr(frame[key], frame.relative_l2).statistic
                )
        results[label] = summary
    result = {
        "code": revision(ROOT),
        "source": folder.name,
        "config": config,
        "train_distance_q95": threshold,
        "results": results,
        "artifact_dir": str(out.relative_to(ROOT)),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(out, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    args = p.parse_args()
    upstream = ROOT.parent / "upstream"
    assert revision(upstream) == REV
    sys.path.insert(0, str(upstream / "permFNO"))
    assess(ROOT / "artifacts" / args.run)
