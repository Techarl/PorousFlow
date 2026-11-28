"""Train-only snapshot POD and geometry-to-coefficient MLP on official Smooth v2."""

import json
import time
import uuid

import h5py
import numpy as np
import torch
from smoke import ROOT, revision
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.functional import avg_pool2d


def load(split):
    with h5py.File(ROOT / f"data/raw/smooth_{split}_2D.h5", "r") as f:
        y = f["output/p"][:].reshape(len(f["name"]), -1)
        x = torch.from_numpy(f["input/fill"][:])
    return avg_pool2d(x, 16).flatten(1), y


def errors(pred, target):
    error = pred - target
    return {
        "mae": float(np.abs(error).mean(dtype=np.float64)),
        "rmse": float(np.sqrt(np.square(error).mean(dtype=np.float64))),
        "rel_l2": float(np.mean(np.linalg.norm(error, axis=1) / np.linalg.norm(target, axis=1))),
    }


def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    start = time.perf_counter()
    out = ROOT / "artifacts" / ("pod-" + uuid.uuid4().hex[:10])
    out.mkdir(parents=True)
    train_x, train_y = load("train")
    mu = train_y.mean(axis=0, dtype=np.float64).astype("float32")
    train_y -= mu
    # Accumulate the snapshot Gram matrix in double precision without a full double copy.
    gram = np.zeros((len(train_y), len(train_y)))
    for block in np.array_split(train_y, 16, axis=1):
        double = block.astype(np.float64)
        gram += double @ double.T
    eig, u = np.linalg.eigh(gram)
    eig, u = eig[::-1].clip(min=0), u[:, ::-1]
    cumulative = eig.cumsum() / eig.sum()
    ranks = {str(q): int(cumulative.searchsorted(q) + 1) for q in (0.95, 0.99)}
    rank = ranks["0.99"]
    basis = ((u[:, :rank].T @ train_y) / np.sqrt(eig[:rank, None])).astype("float32")
    coeff = torch.from_numpy(train_y @ basis.T)
    orth_error = np.abs(basis @ basis.T - np.eye(rank)).max().item()
    scale = coeff.std(dim=0).clamp_min(1e-8)
    xmean, xscale = train_x.mean(0), train_x.std(0).clamp_min(0.01)
    train_x = (train_x - xmean) / xscale
    net = nn.Sequential(nn.Linear(train_x.shape[1], 128), nn.GELU(), nn.Linear(128, rank))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    valid_x, valid_y = load("validation")
    valid_x = (valid_x - xmean) / xscale
    projection = (valid_y - mu) @ basis.T
    oracle = {}
    for q, k in ranks.items():
        oracle[q] = dict(
            rank=k,
            energy=float(cumulative[k - 1]),
            **errors(mu + projection[:, :k] @ basis[:k], valid_y),
        )
    basis_tensor = torch.from_numpy(basis)
    mean_tensor = torch.from_numpy(mu)
    history = []
    for epoch in range(1, 31):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(train_x)).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = (net(train_x[idx]) - coeff[idx] / scale).square().mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        with torch.inference_mode():
            prediction = (net.eval()(valid_x) * scale) @ basis_tensor + mean_tensor
            history.append(
                dict(
                    epoch=epoch,
                    train_standardized_coeff_mse=total / len(train_x),
                    **errors(prediction.numpy(), valid_y),
                )
            )
    with torch.inference_mode():
        sample = valid_x[:1]
        tick = time.perf_counter()
        for _ in range(200):
            (net(sample) * scale) @ basis_tensor + mean_tensor
        ms = (time.perf_counter() - tick) * 1000 / 200
    np.savez_compressed(
        out / "validation_fields.npz",
        prediction=prediction.numpy().reshape(-1, 320, 256),
        residual=(prediction.numpy() - valid_y).reshape(-1, 320, 256),
    )
    torch.save(
        {
            "model": net.state_dict(),
            "basis": basis_tensor,
            "mean": mean_tensor,
            "coeff_scale": scale,
            "xmean": xmean,
            "xscale": xscale,
        },
        out / "pod_mlp.pt",
    )
    result = {
        "code": revision(ROOT),
        "seed": 42,
        "collection": "29m6gyhy2r v2 Smooth",
        "split": ["smooth_train_2D.h5", "smooth_validation_2D.h5"],
        "rows": [len(train_x), len(valid_x)],
        "device": "CPU, 3 computation threads",
        "objective": "MSE of standardized train POD coefficients",
        "geometry_features": "16x16 average pooling, 320 standardized features",
        "epochs": 30,
        "batch": 32,
        "lr": 0.001,
        "adamw_decay": 0.0001,
        "orth_max_error": orth_error,
        "oracle": oracle,
        "mean_control": errors(mu, valid_y),
        "history": history,
        "elapsed_seconds": time.perf_counter() - start,
        "final": history[-1],
        "cpu_ms_per_prepooled_sample": ms,
        "artifact_dir": str(out.relative_to(ROOT)),
        "model_bytes": (out / "pod_mlp.pt").stat().st_size,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(out, oracle, result["final"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
