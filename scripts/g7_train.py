"""Fit the prespecified loss panel; admit only train/development fields before sealing."""

import argparse
import hashlib
import io
import json
import time

import torch
from g6_models import ROOT, json_save, sha, text_sha
from g6_models_train import atomic_weights, contract_hash, tensor_state_sha, torch_setup
from g7_gpu import gpu_job
from g7_models import Fixture, Predictor, RECIPES, loss_for, stratified_metrics
from g7_training_data import locations, nested, read, train_scales


def signature(domain, train, dev, steps, batch, split_path):
    _, _, split = locations(domain)
    split = split if split_path is None else split_path
    return {
        "domain": domain,
        "split": text_sha(split),
        "updates": steps,
        "batch": batch,
        "train": {r["sample_id"]: r["fields_sha256"] for r in train.records},
        "dev": {r["sample_id"]: r["fields_sha256"] for r in dev.records},
        "failed": train.failed + dev.failed,
        "code": {
            name: text_sha(ROOT / "scripts" / name)
            for name in (["g7_native_training.py"] if domain == "native" else [])
            + [
                "g7_train.py",
                "g7_models.py",
                "g7_training_data.py",
                "g6_models.py",
                "unet.py",
            ]
        },
        "protocol": text_sha(ROOT / "research/g7_model_protocol.md"),
        **(
            {"native_protocol": text_sha(ROOT / "research/g7_native_training.md")}
            if domain == "native"
            else {}
        ),
    }


def infer_device(model, data, batch):
    with torch.inference_mode():
        return torch.cat([model(x) for x in data.x.split(batch)])


def train_member(domain, tr, dv, recipe, seed, steps, name, batch, split_path=None):
    root, report, _ = locations(domain)
    dest = root / "runs" / name
    dest.mkdir(exist_ok=True, parents=True)
    best_file = dest / "best.pt"
    finished = dest / "finished.json"
    contract = signature(domain, tr, dv, steps, batch, split_path)
    digest = contract_hash(contract)
    if finished.exists():
        m = json.loads(finished.read_bytes())
        if m["contract_hash"] != digest or sha(best_file) != m["weights_sha256"]:
            raise ValueError(f"Stale or changed fit {name}")
        return m
    start = time.perf_counter()
    torch_setup(seed)
    fix = Fixture(tr.x.shape[-1])
    scales = train_scales(tr, fix, equal_groups=domain == "native")
    tr, dv = [d.scaled_to(scales["scale"], "cuda") for d in [tr, dv]]
    model = Predictor(recipe, fix.height).cuda()
    init = tensor_state_sha(model)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.0001)
    trace, candidates, batches = [], {}, iter([])
    groups = {}
    for i, row in enumerate(tr.records):
        groups.setdefault(row["group_id"], []).append(i)
    group_rows = list(groups.values())
    offsets = [
        int(hashlib.sha256((str(seed) + str(key)).encode()).hexdigest()[:8], 16)
        for key in groups
    ]
    equal_groups = domain == "native" and len(group_rows) < len(tr.records)
    epoch = 0
    torch.cuda.reset_peak_memory_stats()
    progress = 0.0
    for step in range(1, steps + 1):
        try:
            ids = next(batches)
        except StopIteration:
            epoch += 1
            rng = torch.Generator().manual_seed(seed * 100000 + epoch)
            if equal_groups:
                # Rotate siblings across epochs so each group appears once in an epoch.
                selected = torch.tensor(
                    [
                        rows[(epoch + offset - 1) % len(rows)]
                        for rows, offset in zip(group_rows, offsets, strict=True)
                    ]
                )
                perm = selected[torch.randperm(len(selected), generator=rng)]
            else:
                perm = torch.randperm(len(tr.records), generator=rng)
            batches = iter(perm.split(batch))
            ids = next(batches)
        model.train()
        optim.zero_grad(set_to_none=True)
        pred = model(tr.x[ids])
        loss = loss_for(recipe, fix, pred, tr.p[ids], tr.active[ids], scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optim.step()
        sched.step()
        progress += float(loss.detach())
        period = max(1, steps // 20)
        if step % period == 0 or step == steps:
            model.eval()
            val = stratified_metrics(
                fix, infer_device(model, dv, batch), dv.p, dv.active, scales
            )
            elapsed_steps = step - (trace[-1]["step"] if trace else 0)
            trace.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "training_loss": progress / elapsed_steps,
                    **val,
                }
            )
            progress = 0.0
            # Anything above 110% of the best absolute score so far can never satisfy the final guardrail.
            best_abs = min(i["absolute"] for i in trace)
            candidates = {
                k: v for k, v in candidates.items() if v[0] <= 1.10 * best_abs
            }
            if val["absolute"] <= 1.10 * best_abs:
                buf = io.BytesIO()
                torch.save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}, buf
                )
                candidates[step] = (val["absolute"], val["balanced"], buf.getvalue())
    chosen = min(candidates, key=lambda t: (candidates[t][1], candidates[t][0], t))
    state = torch.load(io.BytesIO(candidates[chosen][2]), weights_only=True)
    model.load_state_dict(state)
    model.eval()
    stats = {
        k: stratified_metrics(fix, infer_device(model, d, batch), d.p, d.active, scales)
        for k, d in [("train", tr), ("dev", dv)]
    }
    atomic_weights(
        best_file,
        {
            "state": state,
            "scale": scales["scale"],
            "height": fix.height,
            "recipe": recipe,
            "contract_hash": digest,
        },
    )
    json_save(dest / "contract.json", contract)
    data = {
        "name": name,
        "recipe": recipe,
        "seed": seed,
        "steps": steps,
        "epochs_started": epoch,
        "selected_step": chosen,
        "train_n": len(tr.records),
        "dev_n": len(dv.records),
        "initial_sha256": init,
        "weights_sha256": sha(best_file),
        "checkpoint": best_file.relative_to(ROOT).as_posix(),
        "contract_hash": digest,
        "scale_info": scales,
        "metrics": stats,
        "trace": trace,
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "wall_seconds": time.perf_counter() - start,
    }
    json_save(finished, data)
    print(
        name,
        chosen,
        stats["dev"]["absolute"],
        stats["dev"]["balanced"],
        round(data["wall_seconds"], 2),
        flush=True,
    )
    return data


def coarse_steps():
    runs = json.loads((ROOT / "reports/g7_models/adequacy.json").read_bytes())["runs"]
    if len(runs) == 3 and runs[2]["dev_score"] < 0.97 * runs[1]["dev_score"]:
        return 3200
    return 1600


def main(domain):
    root, report, split = locations(domain)
    if domain != "g6_diagnostic":
        raise ValueError("Use g7_native_training.py for registered native stages")
    tr, dv = read(domain, {"train"}), read(domain, {"dev"})
    budget, batch = coarse_steps(), 16
    screens = []
    small = []
    for frac in (1 / 3, 2 / 3):
        tt = nested(tr, frac)
        small.append(
            train_member(
                domain,
                tt,
                dv,
                "fill_mixed",
                42,
                budget,
                f"nested-{len(tt.records)}-fill_mixed-42",
                batch,
            )
        )
    panel = []
    for seed in (42, 43, 44):
        for recipe in RECIPES:
            existing = next(
                (
                    m
                    for m in screens
                    if m["steps"] == budget
                    and m["recipe"] == recipe
                    and m["seed"] == seed
                ),
                None,
            )
            panel.append(
                existing
                or train_member(
                    domain, tr, dv, recipe, seed, budget, f"{recipe}-{seed}", batch
                )
            )
    for seed in (42, 43, 44):
        if (
            len(
                {
                    r["initial_sha256"]
                    for r in panel
                    if r["seed"] == seed and r["recipe"] != "cnn_drop"
                }
            )
            != 1
        ):
            raise ValueError("FNO ablation initializations differ")

    def summary(r):
        return {k: v for k, v in r.items() if k != "trace"}

    split_hash = text_sha(split)
    json_save(
        report / "selection.json",
        {
            "domain": domain,
            "split_sha256": split_hash,
            "updates": budget,
            "train_ids": [m["sample_id"] for m in tr.records],
            "dev_ids": [m["sample_id"] for m in dv.records],
            "heldout_labels_opened": 0,
            "members": list(map(summary, panel)),
            "learning_curve": list(map(summary, small)),
            "adequacy": list(map(summary, screens)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["g6_diagnostic"])
    domain = p.parse_args().domain
    with gpu_job("fit-" + domain):
        main(domain)
