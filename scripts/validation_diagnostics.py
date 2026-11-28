"""Retrospective diagnostics for frozen group and acquisition trials, without retraining."""

import argparse
import itertools
import json
import math
import sys
import uuid

import h5py
import numpy as np
import pandas as pd
import torch
from decoder_trial import REV, ROOT, Sandstone, build, revision
from evaluate_models import load_predictor
from reliability import features
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def risk_summary(scores, errors):
    scores = np.asarray(scores)
    errors = np.asarray(errors)
    k = math.ceil(len(scores) / 10)
    flagged = set(np.argsort(-scores, kind="stable")[:k])
    worst = set(np.argsort(-errors, kind="stable")[:k])
    hits = len(flagged & worst)
    rho = (
        spearmanr(scores, errors).statistic
        if np.ptp(scores) and np.ptp(errors)
        else None
    )
    return {
        "rho": rho,
        "flagged": k,
        "events": k,
        "hits": hits,
        "precision": hits / k,
        "recall": hits / k,
    }


def input_descriptors(path, rows):
    with h5py.File(path, "r") as h5:
        fill = h5["input/fill"]
        geom, pooled = [], []
        for i in rows:
            x = fill[i]
            geom.append(features(x))
            pooled.append(
                x[0, 32:-32].reshape(16, 16, 16, 16).mean(axis=(1, 3)).ravel()
            )
    return np.asarray(geom), np.asarray(pooled)


@torch.inference_mode()
def prediction_rows(models, data, rows):
    records = []
    for i in rows:
        x, y = data[i]
        x, y = x[None].cuda(), y.cuda()
        preds = torch.stack([net(x)[0] for net in models])
        error = preds.mean(0) - y
        record = {
            "row": i,
            "name": data.handle["name"].asstr()[i],
            "relative_l2": (error.norm() / y.norm()).item(),
            "mse": error.square().mean().item(),
            "mae": error.abs().mean().item(),
            "disagreement": preds.std(0, unbiased=False).square().mean().sqrt().item(),
        }
        for j, member in enumerate(preds):
            record[f"member{j}_mse"] = (member - y).square().mean().item()
        records.append(record)
    return pd.DataFrame(records)


def group(out, spec, protocol):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run = ROOT / "artifacts" / spec
    cfg = json.loads((run / "config.json").read_text())
    train = Sandstone(ROOT / "data/raw" / cfg["train"])
    training = cfg["train_rows"]
    geom, pooled = input_descriptors(train.file, training)
    center = geom.mean(0)
    scale = geom.std(0).clip(min=1e-8)
    geom = (geom - center) / scale
    nets = [load_predictor(f"{spec}/{protocol}-{s}").cuda() for s in cfg["seeds"]]
    official = Sandstone(ROOT / "data/raw/smooth_validation_2D.h5")
    populations = [("official", official, list(range(len(official))))]
    if "heldout_rows" in cfg:
        populations.append(("holdout", train, cfg["heldout_rows"]))
    stats = {}
    for label, dataset, rows in populations:
        g, p = input_descriptors(dataset.file, rows)
        g = (g - center) / scale
        frame = prediction_rows(nets, dataset, rows)
        frame["descriptor_nn"] = cdist(g, geom).min(1)
        frame["descriptor_centroid"] = np.linalg.norm(g, axis=1)
        frame["pooled_nn"] = cdist(p, pooled).min(1) / np.sqrt(p.shape[1])
        frame.to_parquet(out / f"{label}.parquet", index=False)
        stats[label] = {
            "n": len(frame),
            "ensemble_rmse": float(np.sqrt(frame.mse.mean())),
            "ensemble_mae": frame.mae.mean(),
            "relative_l2": frame.relative_l2.mean(),
            "error_quantiles": frame.relative_l2.quantile([0.1, 0.5, 0.9, 1]).tolist(),
            "member_rmse": {
                str(s): float(np.sqrt(frame[f"member{j}_mse"].mean()))
                for j, s in enumerate(cfg["seeds"])
            },
            "signals": {
                k: risk_summary(frame[k], frame.relative_l2)
                for k in (
                    "descriptor_nn",
                    "descriptor_centroid",
                    "pooled_nn",
                    "disagreement",
                )
            },
        }
    return {"config": cfg, "source": spec, "protocol": protocol, "stats": stats}


def pool(out, spec):
    run = ROOT / "artifacts" / spec
    source = json.loads((run / "result.json").read_text())
    cfg = source["config"]
    data = Sandstone(ROOT / "data/raw/smooth_train_2D.h5")
    available = cfg["pool"]
    geometry, _ = input_descriptors(data.file, available)
    geometry = (geometry - geometry.mean(0)) / geometry.std(0).clip(min=1e-8)
    lookup = {row: j for j, row in enumerate(available)}
    pieces, summaries = [], []
    for method, rounds in source["results"].items():
        for current, later in itertools.pairwise(rounds):
            rows = current["rows"]
            key = "shared-32" if len(rows) == 32 else f"{method}-{len(rows)}"
            picked = set(later["rows"]) - set(rows)
            candidates = sorted(set(available) - set(rows))
            nets = []
            for seed in cfg["seeds"]:
                net = build("C").cuda()
                saved = torch.load(
                    run / key / f"seed-{seed}.pt", map_location="cpu", weights_only=True
                )
                assert saved["rows"] == sorted(rows)
                net.load_state_dict(saved["model"])
                nets.append(net.eval())
            frame = prediction_rows(nets, data, candidates)
            frame["stage"] = len(rows)
            frame["strategy"] = method
            frame["selected"] = frame.row.isin(picked)
            previous = geometry[[lookup[i] for i in rows]]
            proposed = geometry[[lookup[i] for i in candidates]]
            frame["distance_to_labeled"] = cdist(proposed, previous).min(1)
            # Squared RMS ensemble spread is monotone in the acquisition score for two members.
            if method == "uncertainty":
                actual = set(frame.nlargest(len(picked), "disagreement").row)
                if actual != picked:
                    raise ValueError(
                        f"Could not reproduce acquisition ranking at {key}"
                    )
            chosen = frame[frame.selected]
            summaries.append(
                {
                    "strategy": method,
                    "starting_budget": len(rows),
                    "candidates": len(frame),
                    "score_vs_rel_l2": risk_summary(
                        frame.disagreement, frame.relative_l2
                    ),
                    "score_vs_mse": risk_summary(frame.disagreement, frame.mse),
                    "selected_relative_l2": chosen.relative_l2.mean(),
                    "candidate_relative_l2": frame.relative_l2.mean(),
                    "selected_nn": chosen.distance_to_labeled.mean(),
                    "candidate_nn": frame.distance_to_labeled.mean(),
                }
            )
            pieces.append(frame)
    pd.concat(pieces).to_parquet(out / "rounds.parquet", index=False)
    return {"source": spec, "config": cfg, "rounds": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["group", "pool"])
    parser.add_argument("source")
    parser.add_argument("--protocol", choices=["C", "U"], default="C")
    args = parser.parse_args()
    if revision(ROOT.parent / "upstream") != REV:
        raise RuntimeError("Pinned upstream revision required")
    sys.path.insert(0, str(ROOT.parent / "upstream/permFNO"))
    out = ROOT / "artifacts" / ("diagnostic-" + uuid.uuid4().hex[:10])
    out.mkdir()
    result = (
        group(out, args.source, args.protocol)
        if args.mode == "group"
        else pool(out, args.source)
    )
    result.update(code=revision(ROOT), mode=args.mode, artifact_dir=out.name)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(out, flush=True)


if __name__ == "__main__":
    main()
