"""Smooth-only offline acquisition pilot. Target reads are limited to acquired rows and validation."""

import argparse
import json
import sys
import time
import uuid

import h5py
import numpy as np
import torch
from decoder_trial import (
    REV,
    ROOT,
    Sandstone,
    build,
    checkpoint,
    evaluate,
    field_loss,
    revision,
    weights,
)
from reliability import features
from scipy.spatial.distance import cdist
from torch import nn
from torch.utils.data import DataLoader, Subset


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return torch.stack([model(x) for model in self.members]).mean(0)


def fit(rows, train, valid, dest):
    dest.mkdir()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    members = []
    curves = []
    for seed in (42, 43):
        torch.manual_seed(seed)
        model = build("C").cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        losses = []
        for epoch in range(5):
            order = np.random.default_rng(seed + epoch * 1000).permutation(sorted(rows))
            total = mass = 0.0
            for x, y in DataLoader(Subset(train, order.tolist()), batch_size=2):
                x, y = x.cuda(), y.cuda()
                mask = weights(x)
                opt.zero_grad(set_to_none=True)
                loss = field_loss(model(x), y, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_value_(model.parameters(), 0.1)
                opt.step()
                total += loss.item() * mask.sum().item()
                mass += mask.sum().item()
            losses.append(total / mass)
        checkpoint(
            dest / f"seed-{seed}.pt",
            {
                "rows": sorted(rows),
                "seed": seed,
                "model": model.state_dict(),
                "loss": losses,
            },
        )
        members.append(model.eval())
        curves.append(losses)
    ensemble = Ensemble(members)
    metrics = evaluate(ensemble, DataLoader(valid, batch_size=2))
    with torch.inference_mode():
        x, y = valid[0]
        pred = ensemble(x[None].cuda()).cpu()[0]
        np.savez_compressed(
            dest / "fields.npz",
            fill=x.numpy(),
            target=y.numpy(),
            prediction=pred.numpy(),
        )
    torch.cuda.synchronize()
    return ensemble, {
        "rows": sorted(rows),
        "scores": metrics,
        "loss": curves,
        "seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def select(method, count, rows, pool, vectors, ensemble, h5, rng):
    remaining = sorted(set(pool) - set(rows))
    if method == "random":
        return rng.choice(remaining, count, replace=False).tolist()
    if method == "uncertainty":
        scores = []
        with torch.inference_mode():
            for i in remaining:
                x = torch.from_numpy(h5["input/fill"][i : i + 1]).cuda()
                a, b = (m(x) for m in ensemble.members)
                scores.append((a - b).square().mean().item())
        return [
            remaining[j] for j in np.argsort(-np.asarray(scores), kind="stable")[:count]
        ]
    # Greedy farthest-first coverage, updating distance after each acquisition.
    distances = cdist(vectors[remaining], vectors[rows]).min(axis=1)
    selected = []
    for _ in range(count):
        j = int(distances.argmax())
        selected.append(remaining[j])
        distances = np.minimum(
            distances, cdist(vectors[remaining], vectors[[remaining[j]]]).ravel()
        )
        distances[[remaining.index(i) for i in selected]] = -1
    return selected


def main(pool_seed=901):
    upstream = ROOT.parent / "upstream"
    assert revision(upstream) == REV
    sys.path.insert(0, str(upstream / "permFNO"))
    train = Sandstone(ROOT / "data/raw/smooth_train_2D.h5")
    valid = Sandstone(ROOT / "data/raw/smooth_validation_2D.h5")
    groups = json.loads((ROOT / "data/metadata/smooth_group_split.json").read_text())
    redundant = {j for group in groups["multirow_groups"] for j in group[1:]}
    rng = np.random.default_rng(pool_seed)
    pool = rng.choice(
        sorted(set(range(len(train))) - redundant), 256, replace=False
    ).tolist()
    initial = pool[:32]
    out = ROOT / "artifacts" / ("acquisition-" + uuid.uuid4().hex[:10])
    out.mkdir()
    config = {
        "code": revision(ROOT),
        "upstream": REV,
        "dataset": "29m6gyhy2r v2 official Smooth",
        "seeds": [42, 43],
        "pool_seed": pool_seed,
        "random_acquisition_seed": 902,
        "pool": pool,
        "budgets": [32, 64, 96],
        "model": "C, two 8x8-mode layers, width 32, FP32",
        "lr": 0.001,
        "decay": 0.0001,
        "batch": 2,
        "epochs": 5,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    base, first = fit(initial, train, valid, out / "shared-32")
    results = {}
    with h5py.File(train.file, "r") as h5:
        vectors = np.zeros((len(train), 18))
        for i in pool:
            vectors[i] = features(h5["input/fill"][i])
        vectors[pool] = (vectors[pool] - vectors[pool].mean(0)) / vectors[pool].std(
            0
        ).clip(min=1e-8)
        for method in ("random", "uncertainty", "diversity"):
            rows = list(initial)
            ensemble = base
            results[method] = [first]
            generator = np.random.default_rng(902)
            for budget in (64, 96):
                rows.extend(
                    select(
                        method,
                        budget - len(rows),
                        rows,
                        pool,
                        vectors,
                        ensemble,
                        h5,
                        generator,
                    )
                )
                assert len(set(rows)) == budget
                ensemble, record = fit(rows, train, valid, out / f"{method}-{budget}")
                results[method].append(record)
                (out / "result.json").write_text(
                    json.dumps({"config": config, "results": results}, indent=2)
                )
                print(out, method, budget, record["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-seed", type=int, default=901)
    main(parser.parse_args().pool_seed)
