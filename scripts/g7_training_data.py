"""Load exactly the allowed training populations and freeze train-only normalization."""

import json
from pathlib import Path

import numpy as np
import torch

from g6_models import ROOT, sha, text_sha
from g6_models_train import Rows, read_split
from g7_models import Fixture


def locations(domain):
    if domain not in ("g6_diagnostic", "native"):
        raise ValueError(domain)
    split = ROOT / (
        "data/metadata/g6_split.json"
        if domain == "g6_diagnostic"
        else "data/metadata/g7_split.json"
    )
    return (
        ROOT / "artifacts/g7_models" / domain,
        ROOT / "reports/g7_models" / domain,
        split,
    )


def read(domain, roles, split_path=None):
    if domain == "g6_diagnostic":
        return read_split(set(roles))
    _, _, split = locations(domain)
    split = split if split_path is None else split_path
    spec = json.loads(split.read_bytes())
    selected = [r for r in spec["rows"] if r["split"] in roles]
    if not selected:
        raise ValueError(f"No native rows for roles {roles}")
    rows, failed, features, pressure, active = [], [], [], [], []
    fix = Fixture(128)
    for r in selected:
        folder = ROOT / "artifacts/g7_reference" / "labels" / r["sample_id"]
        result = json.loads((folder / "result.json").read_bytes())
        if result["status"] != "passed":
            failed.append({"sample_id": r["sample_id"], "status": result["status"]})
            continue
        path = folder / "fields.npz"
        digest = sha(path)
        if digest != result["fields_sha256"]:
            raise ValueError(f"Corrupt native fields {path}")
        with np.load(path, allow_pickle=False) as f:
            solid, a = f["solid"], f["active"]
            p = f["pressure"].astype("f4")
        mask = ROOT / r["mask_path"]
        if sha(mask) != r["mask_sha256"] or not np.array_equal(
            np.load(mask), solid[fix.core]
        ):
            raise ValueError(f"Native geometry changed {mask}")
        if np.any(solid & a) or np.any(p[~a] != 0) or not np.isfinite(p).all():
            raise ValueError(f"Pressure/active domain mismatch {path}")
        if abs(p[fix.downstream].mean()) > max(1e-12, 1e-5 * np.max(abs(p))):
            raise ValueError(f"Unexpected gauge {path}")
        features.append(fix.features(solid))
        pressure.append(torch.from_numpy(p))
        active.append(torch.from_numpy(a.astype(bool)))
        rows.append({**r, "fields_sha256": digest})
    if not rows:
        if {"train", "dev"} & set(roles):
            raise ValueError(f"No successful fitting references for {roles}")
        shape = (fix.width, fix.height)
        return Rows(
            [],
            failed,
            torch.empty(0, 2, *shape),
            torch.empty(0, *shape),
            torch.empty(0, *shape, dtype=torch.bool),
        )
    return Rows(
        rows, failed, torch.stack(features), torch.stack(pressure), torch.stack(active)
    )


def compact(rows, idx):
    return Rows(
        [rows.records[i] for i in idx],
        rows.failed,
        rows.x[idx],
        rows.p[idx],
        rows.active[idx],
    )


def train_scales(train, fix, equal_groups=False):
    p = train.p
    s = float((p.square().sum((1, 2)) / train.active.sum((1, 2))).mean().sqrt())
    d = fix.drop(p).numpy().astype("f8") / s
    if s <= 0 or not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError("Invalid train-only pressure normalization")
    if equal_groups and len({r["group_id"] for r in train.records}) < len(
        train.records
    ):
        from collections import Counter

        count = Counter(r["group_id"] for r in train.records)
        weights = np.asarray([1 / count[r["group_id"]] for r in train.records])
        per_case = (p.square().sum((1, 2)) / train.active.sum((1, 2))).double().numpy()
        s = float(np.sqrt(np.average(per_case, weights=weights)))
        d = fix.drop(p).numpy().astype("f8") / s
        idx = np.argsort(d)
        w = weights[idx]
        grid = (np.cumsum(w) - 0.5 * w) / sum(w)
        md, low, a, b = np.interp([0.5, 0.1, 1 / 3, 2 / 3], grid, d[idx])
        return {
            "scale": s,
            "drop_median": float(md),
            "mix_floor": float(low),
            "eval_floor": 0.01 * float(md),
            "tertiles": [float(a), float(b)],
        }
    return {
        "scale": s,
        "drop_median": float(np.median(d)),
        "mix_floor": float(np.quantile(d, 0.1)),
        "eval_floor": float(0.01 * np.median(d)),
        "tertiles": np.quantile(d, [1 / 3, 2 / 3]).tolist(),
    }


def nested(train, fraction):
    """Interleave group representatives by family, porosity third and coarse clearance."""
    if fraction == 1:
        return train
    import hashlib
    from collections import defaultdict

    groups = defaultdict(list)
    for i, r in enumerate(train.records):
        groups[r["group_id"]].append(i)
    phi = np.array([r["porosity"] for r in train.records])
    cuts = np.quantile(phi, [1 / 3, 2 / 3])
    bins = defaultdict(list)

    def hashed(k):
        return hashlib.sha256(("g7/learning-curve/" + k).encode()).hexdigest()

    for g in sorted(groups, key=hashed):
        i = min(groups[g], key=lambda i: hashed(train.records[i]["sample_id"]))
        meta = train.records[i]
        bins[meta["family"], int(np.searchsorted(cuts, meta["porosity"]))].append(g)
    ranked = sorted(
        ((i + 0.5) / len(gs), hashed(g), g)
        for gs in bins.values()
        for i, g in enumerate(gs)
    )
    selected = {g for _, _, g in ranked[: max(1, int(np.ceil(len(ranked) * fraction)))]}
    return compact(
        train, [i for i, r in enumerate(train.records) if r["group_id"] in selected]
    )
