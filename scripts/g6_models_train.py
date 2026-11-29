"""Fit the preregistered models on completed training/development labels; seal weights."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import platform
import time
from dataclasses import dataclass

import numpy as np
import torch
from g6_models import (
    CFG,
    FNO_ARMS,
    LABELS,
    PROTOCOL,
    REPORT,
    ROOT,
    RUNS,
    SHAPE,
    SPLIT,
    NeuralPressure,
    feature_tensor,
    fit_regression,
    json_save,
    loss_function,
    sha,
    tap_drop,
    text_sha,
    validation_score,
)


@dataclass
class Rows:
    records: list
    failed: list
    x: torch.Tensor
    p: torch.Tensor
    active: torch.Tensor

    def scaled_to(self, scale, device):
        return Rows(
            self.records,
            self.failed,
            self.x.to(device),
            self.p.to(device) / scale,
            self.active.to(device),
        )


def read_split(roles):
    # Select split first. Reading the split metadata never opens a different split's labels.
    frozen = json.loads(SPLIT.read_bytes())["rows"]
    selected = [r for r in frozen if r["split"] in roles]
    if not selected:
        raise ValueError(f"No assignments for {roles}")
    records, failed, features, pressure, activity = [], [], [], [], []
    for s in selected:
        item = s["sample_id"]
        folder = LABELS / item
        result = json.loads((folder / "result.json").read_bytes())
        if result["status"] != "passed":
            failed.append(
                {"sample_id": item, "split": s["split"], "status": result["status"]}
            )
            continue
        path = folder / "fields.npz"
        digest = sha(path)
        if digest != result["fields_sha256"]:
            raise ValueError(f"Corrupt reference fields for {item}")
        with np.load(path, allow_pickle=False) as data:
            solid = data["solid"]
            active = data["active"].astype(bool)
            p = data["pressure"].astype("float32")
        mask_path = ROOT / s["mask_path"]
        if sha(mask_path) != s["mask_sha256"]:
            raise ValueError(f"Changed frozen input mask for {item}")
        source = np.load(mask_path, allow_pickle=False)
        if not np.array_equal(source, solid[4:36]) or np.any(solid & active):
            raise ValueError(f"Reference geometry/active disagreement for {item}")
        if p.shape != SHAPE or not np.isfinite(p).all() or np.any(p[~active] != 0):
            raise ValueError(f"Invalid pressure contract for {item}")
        if abs(p[37:39].mean()) > max(1.0e-14, 1.0e-6 * np.abs(p[active]).max()):
            raise ValueError(f"Outlet gauge mismatch for {item}")
        features.append(feature_tensor(solid))
        pressure.append(torch.from_numpy(p))
        activity.append(torch.from_numpy(active))
        records.append({**s, "fields_sha256": digest})
    if not records:
        return Rows(
            [],
            failed,
            torch.empty(0, 2, *SHAPE),
            torch.empty(0, *SHAPE),
            torch.empty(0, *SHAPE, dtype=torch.bool),
        )
    return Rows(
        records,
        failed,
        torch.stack(features),
        torch.stack(pressure),
        torch.stack(activity),
    )


def atomic_weights(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(path)


def contract_hash(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def feature_record(train, dev):
    torch.set_num_threads(2)
    scale = (
        (train.p.square().sum((1, 2)) / train.active.sum((1, 2))).mean().sqrt().item()
    )
    drops = tap_drop(train.p).abs().numpy()
    if not np.isfinite(scale) or scale <= 0 or np.median(drops) <= 0:
        raise ValueError("Invalid training pressure scale")
    return {
        "protocol": text_sha(PROTOCOL),
        "split": text_sha(SPLIT),
        "model_code": text_sha(ROOT / "scripts/g6_models.py"),
        "fit_code": text_sha(ROOT / "scripts/g6_models_train.py"),
        "scale": scale,
        "weak_drop_floor": float(np.median(drops)) * CFG["weak_drop_scale_fraction"],
        "p_train_min": train.p[train.active].min().item(),
        "p_train_max": train.p[train.active].max().item(),
        "data": {
            k: {r["sample_id"]: r["fields_sha256"] for r in rows.records}
            for k, rows in [("train", train), ("dev", dev)]
        },
        "failed": train.failed + dev.failed,
    }


def torch_setup(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def tensor_state_sha(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        a = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode() + b"\0" + str(a.dtype).encode() + b"\0")
        digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
        digest.update(a.tobytes())
    return digest.hexdigest()


def fit_one(arm, seed, lr, epochs, train, dev, contract, name):
    directory = RUNS / name
    path, done = directory / "best.pt", directory / "finished.json"
    if done.exists():
        row = json.loads(done.read_bytes())
        if row["contract"] != contract["hash"] or row["weights_sha256"] != sha(path):
            raise ValueError(f"Signature mismatch for {done}")
        return row
    directory.mkdir(parents=True, exist_ok=True)
    torch_setup(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    net = NeuralPressure(arm).cuda()
    initial_sha = tensor_state_sha(net)
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, epochs, eta_min=lr * 0.05
    )
    best = float("inf")
    trace = []
    for epoch in range(1, epochs + 1):
        gen = torch.Generator().manual_seed(seed * 100000 + epoch)
        net.train()
        total = 0.0
        for idx in torch.randperm(len(train.records), generator=gen).split(
            CFG["batch_size"]
        ):
            idx = idx.cuda()
            optim.zero_grad(set_to_none=True)
            pred = net(train.x[idx])
            loss = loss_function(
                pred,
                train.p[idx],
                train.active[idx],
                arm.endswith("engineering") or arm == "cnn",
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            optim.step()
            total += loss.item() * len(idx)
        scheduler.step()
        rec = {"epoch": epoch, "train_loss": total / len(train.records)}
        if epoch % CFG["check_every_epochs"] == 0:
            net.eval()
            with torch.inference_mode():
                pred = torch.cat([net(z) for z in dev.x.split(CFG["batch_size"])])
                score = (
                    validation_score(pred, dev.p, dev.active).item() * contract["scale"]
                )
            rec["development_score"] = score
            if score < best:
                best, chosen = score, epoch
                atomic_weights(
                    path,
                    {
                        "model": arm,
                        "seed": seed,
                        "epoch": epoch,
                        "lr": lr,
                        "scale": contract["scale"],
                        "protocol": contract["protocol"],
                        "contract": contract["hash"],
                        "state": net.state_dict(),
                    },
                )
        trace.append(rec)
    torch.cuda.synchronize()
    row = {
        "model": arm,
        "seed": seed,
        "lr": lr,
        "epoch": chosen,
        "epochs_run": epochs,
        "initial_state_sha256": initial_sha,
        "parameters": sum(p.numel() for p in net.parameters()),
        "dev_score": best,
        "weights_sha256": sha(path),
        "contract": contract["hash"],
        "trace": trace,
        "checkpoint": path.relative_to(ROOT).as_posix(),
        "seconds": time.perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "weight_file_bytes": path.stat().st_size,
    }
    json_save(done, row)
    print(name, chosen, best, round(row["seconds"], 2), flush=True)
    return row


def train_study():
    started = time.perf_counter()
    train, dev = read_split({"train"}), read_split({"dev"})
    if len(train.records) < 8 or len(dev.records) < 2:
        raise ValueError("Insufficient accepted training/development references")
    contract = feature_record(train, dev)
    contract["hash"] = contract_hash(contract)
    json_save(REPORT / "train_contract.json", contract)
    train, dev = (
        train.scaled_to(contract["scale"], "cuda"),
        dev.scaled_to(contract["scale"], "cuda"),
    )
    selected = []
    trials = []
    for lr in CFG["cnn"]["learning_rates"]:
        trials.append(
            fit_one(
                "cnn",
                42,
                lr,
                CFG["screen_epochs"],
                train,
                dev,
                contract,
                f"screen-cnn-{lr}",
            )
        )
    cnn_lr = min(trials, key=lambda r: (r["dev_score"], r["lr"]))["lr"]
    for arm in [*FNO_ARMS, "cnn"]:
        for seed in CFG["seeds"]:
            selected.append(
                fit_one(
                    arm,
                    seed,
                    cnn_lr if arm == "cnn" else CFG["fno"]["lr"],
                    CFG["epochs"],
                    train,
                    dev,
                    contract,
                    f"{arm}-{seed}",
                )
            )
    for seed in CFG["seeds"]:
        hashes = {
            m["initial_state_sha256"]
            for m in selected
            if m["model"] in FNO_ARMS and m["seed"] == seed
        }
        if len(hashes) != 1:
            raise ValueError(f"Matched FNO initialization failed for seed {seed}")
    for arm in ("low_rank", "scalar"):
        path = RUNS / f"{arm}-0" / "best.pt"
        done = path.with_name("finished.json")
        if done.exists():
            row = json.loads(done.read_bytes())
            if (
                row["contract"] != contract["hash"]
                or sha(path) != row["weights_sha256"]
            ):
                raise ValueError(f"Invalid baseline receipt {arm}")
        else:
            start = time.perf_counter()
            state = fit_regression(arm, train.x, train.p, train.active)
            atomic_weights(
                path,
                {
                    "model": arm,
                    "seed": 0,
                    "state": state,
                    "scale": contract["scale"],
                    "contract": contract["hash"],
                    "protocol": contract["protocol"],
                },
            )
            row = {
                "model": arm,
                "seed": 0,
                "checkpoint": path.relative_to(ROOT).as_posix(),
                "weights_sha256": sha(path),
                "weight_file_bytes": path.stat().st_size,
                "contract": contract["hash"],
                "seconds": time.perf_counter() - start,
                "parameters": sum(a.numel() for a in state.values()),
            }
            json_save(done, row)
        selected.append(row)
    seal = {
        "id": "unified-models-sealed-v1",
        "protocol": contract["protocol"],
        "contract": contract["hash"],
        "all_development_selection_finished": True,
        "heldout_labels_opened": 0,
        "cnn_chosen_lr": cnn_lr,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "elapsed_this_invocation_s": time.perf_counter() - started,
        "screening_runs": trials,
        "members": selected,
    }
    json_save(REPORT / "selection.json", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    from g6_models_budget import gpu_job

    with gpu_job("train"):
        train_study()
