"""Unlock evaluation after verifying every final model and every fit membership hash."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from g6_models import (
    CFG,
    DOWN,
    FNO_ARMS,
    PROTOCOL,
    REPORT,
    ROOT,
    RUNS,
    SPLIT,
    UP,
    A,
    B,
    feature_tensor,
    json_save,
    load_predictor,
    near_wall,
    sha,
    text_sha,
)
from g6_models_train import contract_hash, feature_record, read_split, torch_setup


def metric_row(meta, pred, true, active, solid, scale_info, scalar=False):
    core = active.copy()
    core[:A] = False
    core[B:] = False
    buf = active & ~core
    near = near_wall(solid) & core
    true_drop = float(true[UP].mean(dtype="f8") - true[DOWN].mean(dtype="f8"))
    pred_drop = (
        float(pred)
        if scalar
        else float(pred[UP].mean(dtype="f8") - pred[DOWN].mean(dtype="f8"))
    )
    error = pred_drop - true_drop
    row = {k: meta[k] for k in ("sample_id", "group_id", "family", "split", "porosity")}
    row.update(
        n_core_active=int(core.sum()),
        n_near_wall=int(near.sum()),
        drop_true=true_drop,
        drop_pred=pred_drop,
        drop_error=error,
        drop_abs_error=abs(error),
        drop_relative_abs=abs(error / true_drop)
        if abs(true_drop) >= scale_info["weak_drop_floor"]
        else None,
    )
    if scalar:
        return row
    diff = np.asarray(pred, dtype="f8") - true
    for key, mask in (
        ("core_rmse", core),
        ("near_wall_rmse", near),
        ("buffer_rmse", buf),
        ("full_rmse", np.ones_like(core)),
    ):
        row[key] = float(np.sqrt(np.mean(diff[mask] ** 2))) if mask.any() else None
    true_norm = np.linalg.norm(true[core].astype("f8"))
    row.update(
        core_relative_l2=float(np.linalg.norm(diff[core]) / true_norm)
        if true_norm
        else None,
        below_train_min_fraction=float(
            (pred[active] < scale_info["p_train_min"]).mean()
        ),
        above_train_max_fraction=float(
            (pred[active] > scale_info["p_train_max"]).mean()
        ),
    )
    return row


def timing(model, x, scale, scalar):
    # Include gauge (inside model) and derived drop; values remain on-device.
    def invoke():
        result = model(x[:1]) * scale
        if not scalar:
            return result, result[:, UP, :].mean() - result[:, DOWN, :].mean()
        return result

    for _ in range(20):
        invoke()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(100):
        invoke()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 10  # milliseconds per forward


def verify_training_contract(expected, contract):
    payload = {k: v for k, v in contract.items() if k != "hash"}
    if contract["hash"] != expected or contract_hash(payload) != expected:
        raise ValueError("Stored training contract digest does not match its contents")
    current = feature_record(read_split({"train"}), read_split({"dev"}))
    if current != payload:
        raise ValueError(
            "Live train/dev membership, input digest, fit implementation or scaling changed"
        )


def verify_seal(seal, contract):
    verify_training_contract(seal["contract"], contract)
    expected = {(arm, seed) for arm in [*FNO_ARMS, "cnn"] for seed in CFG["seeds"]} | {
        ("low_rank", 0),
        ("scalar", 0),
    }
    if (
        seal["contract"] != contract["hash"]
        or seal["protocol"] != text_sha(PROTOCOL)
        or contract["split"] != text_sha(SPLIT)
        or contract["model_code"] != text_sha(ROOT / "scripts/g6_models.py")
        or not seal["all_development_selection_finished"]
        or seal["heldout_labels_opened"] != 0
    ):
        raise ValueError("Invalid final model selection seal")
    members = seal["members"]
    if {(m["model"], m["seed"]) for m in members} != expected or len(members) != len(
        expected
    ):
        raise ValueError("Unfinished model panel")
    for m in members:
        if (
            m["contract"] != contract["hash"]
            or sha(ROOT / m["checkpoint"]) != m["weights_sha256"]
        ):
            raise ValueError(f"Model changed after selection: {m['checkpoint']}")


def main():
    start = time.perf_counter()
    torch_setup(42)
    seal = json.loads((REPORT / "selection.json").read_bytes())
    contract = json.loads((REPORT / "train_contract.json").read_bytes())
    verify_seal(seal, contract)
    roles = {r["split"] for r in json.loads(SPLIT.read_bytes())["rows"]} - {"train"}
    # Include dev for comparison; no test example was consulted during model selection.
    rows = read_split(roles)
    if not rows.records:
        raise ValueError("No usable evaluation references")
    ids = [r["sample_id"] for r in rows.records]
    x = rows.x.cuda()
    exports = RUNS / "exports"
    exports.mkdir(exist_ok=True, parents=True)
    results, latencies, files = [], [], {}
    feature_secs = time.perf_counter()
    for f in rows.x:
        feature_tensor(f[0].bool().numpy())
    feature_ms = (time.perf_counter() - feature_secs) * 1000 / len(rows.records)
    for spec in seal["members"]:
        arm, seed = spec["model"], spec["seed"]
        scalar = arm == "scalar"
        model, scale = load_predictor(ROOT / spec["checkpoint"], "cuda")
        with torch.inference_mode():
            pred = (
                torch.cat(
                    [model(batch) * scale for batch in x.split(CFG["batch_size"])]
                )
                .cpu()
                .numpy()
            )
            latency = timing(model, x, scale, scalar)
        latencies.append(
            {
                "model": arm,
                "seed": seed,
                "single_forward_and_drop_ms": latency,
                "feature_preparation_cpu_ms_per_row": feature_ms,
                "device": torch.cuda.get_device_name(),
            }
        )
        file = exports / f"{arm}-{seed}.npz"
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, sample_id=np.asarray(ids), **{("drop" if scalar else "pressure"): pred}
        )
        tmp.replace(file)
        files[file.relative_to(ROOT).as_posix()] = sha(file)
        for i, meta in enumerate(rows.records):
            row = metric_row(
                meta,
                pred[i],
                rows.p[i].numpy(),
                rows.active[i].numpy(),
                rows.x[i, 0].bool().numpy(),
                contract,
                scalar,
            )
            results.append(dict(**row, model=arm, seed=seed))
    table = REPORT / "rows.parquet"
    pd.DataFrame(results).to_parquet(table, index=False)
    pd.DataFrame(latencies).to_csv(REPORT / "inference_cost.csv", index=False)
    json_save(
        REPORT / "evaluation.json",
        {
            "seal": text_sha(REPORT / "selection.json"),
            "table_sha256": sha(table),
            "export_sha256": files,
            "evaluation_code": text_sha(Path(__file__)),
            "label_sha256": {r["sample_id"]: r["fields_sha256"] for r in rows.records},
            "failed_labels": rows.failed,
            "seconds": time.perf_counter() - start,
            "eval_rows": len(ids),
        },
    )
    print(
        "exported",
        len(results),
        "case/members;",
        len(rows.failed),
        "excluded label attempts",
    )


if __name__ == "__main__":
    from g6_models_budget import gpu_job

    with gpu_job("evaluate"):
        main()
