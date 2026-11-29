"""Verify scheduler receipts, replay the selected Adam checkpoints, and report errors.

Use the training environment (PyTorch and torchvision), CPU only.
python scripts/dual_b_neural_report.py small_cnn --inbox ../parallel_jobs/g7_plus
Omit --inbox to reproduce from already archived, verified weights.
"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from dual_b_neural import network
from dual_b_pixels import TABLE, load_corrections, solid_mask

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/metadata/dual_b_rows_stb.tsv"
SPLIT = ROOT / "reports/dual_b_models/split_features.csv"
OUT = ROOT / "reports/dual_b_neural"
MODELS = ("small_cnn", "resnet18", "vgg19_control")
OUTPUTS = {"best.pt", "predictions.csv", "run.json"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return
    if path.suffix in {".json", ".csv", ".tsv", ".py"}:
        lf = raw.replace(b"\r\n", b"\n")
        if expected in {
            hashlib.sha256(lf).hexdigest(),
            hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
        }:
            return
    raise ValueError(f"Digest mismatch {path}")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def table(path, sep=","):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=sep))


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def archive(name, inbox):
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    job = "dual-b-" + name.replace("_", "-") + "-s42"
    base = inbox if inbox is not None else dest
    req, rec = base / f"request_{job}.json", base / f"receipt_{job}.json"
    receipt = json.loads(rec.read_bytes())
    if (receipt["job_id"], receipt["status"], receipt["exit_code"]) != (
        job,
        "complete",
        0,
    ):
        raise RuntimeError(f"Scheduler has not marked {job} complete")
    verify(req, receipt["request_sha256"])
    request = json.loads(req.read_bytes())
    for rel, sha in request["inputs_sha256"].items():
        verify(ROOT / rel, sha)
    products = {
        Path(p.replace("\\", "/")).name: info for p, info in receipt["products"].items()
    }
    if set(products) != OUTPUTS or len(receipt["products"]) != len(OUTPUTS):
        raise ValueError(f"Unexpected scheduler outputs {products}")
    source = ROOT / "artifacts/dual_b_neural/published_sensitivity" / name
    for filename, info in products.items():
        path = (source if inbox is not None else dest) / filename
        verify(path, info["sha256"])
        if inbox is not None:
            shutil.copyfile(path, dest / filename)
    if inbox is not None:
        shutil.copyfile(req, dest / req.name)
        shutil.copyfile(rec, dest / rec.name)
    return dest, receipt


def metrics(rows):
    k = np.array([r["published_k"] for r in rows])
    pred = np.array([r["predicted_k"] for r in rows])
    err = pred - k
    valid = pred > 0
    denom = np.sum((k - k.mean()) ** 2)
    ratio = abs(err) / k
    return {
        "n": len(k),
        "nonpositive": int(np.sum(~valid)),
        "log_mae_n": int(valid.sum()),
        "mae": float(np.mean(abs(err))),
        "mape_pct": float(100 * ratio.mean()),
        "r2": float(1 - err.dot(err) / denom) if denom > 0 else None,
        "log_mae_on_positive": float(np.abs(np.log(pred[valid] / k[valid])).mean())
        if valid.any()
        else None,
        "p90_abs_error": float(np.quantile(abs(err), 0.9)),
        "p90_relative_pct": float(100 * np.quantile(ratio, 0.9)),
    }


def reduce_rows(scored):
    groups = defaultdict(list)
    for r in scored:
        dims = ["all", "family", "folder"]
        if r["split"].startswith("external"):
            dims.append("parent_id")
        for dim in dims:
            groups[
                (r["split"], r["tier"], dim, "all" if dim == "all" else r[dim])
            ].append(r)
    return [
        dict(split=s, tier=t, dimension=d, value=v, **metrics(rows))
        for (s, t, d, v), rows in sorted(groups.items())
    ]


@torch.inference_mode()
def infer(model, ckpt, cases, corrections):
    start = perf_counter()
    x = np.stack(
        [
            np.rot90(
                solid_mask((ROOT / r["geometry_path"]).read_bytes(), r, corrections), -1
            )
            for r in cases
        ]
    )
    end_pre = perf_counter()
    pred = []
    for i in range(0, len(x), 16):
        batch = torch.from_numpy(np.ascontiguousarray(x[i : i + 16])).float()[:, None]
        pred.extend((model(batch).flatten() * ckpt["scale"] + ckpt["mean"]).tolist())
    return np.asarray(pred), {
        "image_check_decode_s": end_pre - start,
        "batch_inference_s": perf_counter() - end_pre,
    }


def report(name, inbox):
    dest, receipt = archive(name, inbox)
    orig = table(ROOT / "data/metadata/dual_b_rows.tsv", "\t")
    audit = {r["sample_id"]: r for r in table(AUDIT, "\t")}
    split = {r["sample_id"]: r for r in table(SPLIT)}
    if len(orig) != 5200 or len(audit) != len(orig) or len(split) != len(audit):
        raise ValueError("Expected full 5,200-row audit and partition")
    for old in orig:
        r = audit[old["sample_id"]]
        if r["role"] == "synthetic" and (
            int(r["pil_to_stb_changed_pixels"])
            or any(
                old[k] != r[k]
                for k in ("role", "tier", "geometry_sha256", "published_k")
            )
        ):
            raise ValueError(
                f"Synthetic training/evaluation contract changed for {r['sample_id']}"
            )
    synthetic = {
        k: s
        for k, s in split.items()
        if s["role"] == "synthetic"
        and s["eligible"] == "True"
        and s["split"] in {"train", "internal", "dev"}
    }
    counts = Counter(r["split"] for r in synthetic.values())
    if counts != {"train": 3147, "dev": 675, "internal": 675}:
        raise ValueError(f"Unexpected synthetic split {counts}")
    ckpt = torch.load(dest / "best.pt", map_location="cpu", weights_only=True)
    run = json.loads((dest / "run.json").read_bytes())
    train = np.array(
        [
            float(audit[k]["published_k"])
            for k, s in synthetic.items()
            if s["split"] == "train"
        ]
    )
    if (
        ckpt["network"] != name
        or ckpt["epoch"] != int(np.argmin(run["dev_mae_by_epoch"])) + 1
        or not np.allclose(
            [train.mean(), train.std()],
            [ckpt["mean"], ckpt["scale"]],
            rtol=1e-12,
            atol=0,
        )
        or any(run["counts"][s] != n for s, n in counts.items())
    ):
        raise ValueError(
            "Checkpoint, best-development epoch or train-only scalar transform mismatch"
        )
    model = network(name).cpu().eval()
    model.load_state_dict(ckpt["model"], strict=True)
    if sum(p.numel() for p in model.parameters()) != run["parameter_count"]:
        raise ValueError("Parameter count mismatch")

    def make_row(r, s, pred):
        return {
            "sample_id": r["sample_id"],
            "split": s,
            "folder": r["folder"],
            "family": r["family"],
            "parent_id": r["parent_id"],
            "tier": int(r["tier"]),
            "published_k": float(r["published_k"]),
            "predicted_k": float(pred),
        }

    scored = []
    for p in table(dest / "predictions.csv"):
        if p["split"] not in ("dev", "internal"):
            continue
        k = p["sample_id"]
        r = audit[k]
        if (
            synthetic[k]["split"] != p["split"]
            or p["tier"] != r["tier"]
            or p["folder"] != r["folder"]
            or p["family"] != r["family"]
            or float(p["published_k"]) != float(r["published_k"])
        ):
            raise ValueError(f"Unexpected worker row {k}")
        scored.append(make_row(r, p["split"], p["predicted_k"]))
    expected = {k for k, s in synthetic.items() if s["split"] in {"dev", "internal"}}
    if len(scored) != len(expected) or {r["sample_id"] for r in scored} != expected:
        raise ValueError("Worker development/internal rows differ from frozen split")
    dev = [r for r in scored if r["split"] == "dev"]
    if not np.isclose(
        metrics(dev)["mae"], min(run["dev_mae_by_epoch"]), rtol=1e-5, atol=1e-13
    ):
        raise ValueError("Saved predictions and selected epoch metric differ")
    corrections = load_corrections(TABLE)
    controls = sorted(dev, key=lambda r: r["sample_id"])[::80]
    held, _ = infer(model, ckpt, [audit[r["sample_id"]] for r in controls], corrections)
    control_error = float(
        np.max(np.abs(held - np.array([r["predicted_k"] for r in controls])))
    )
    if control_error > ckpt["scale"] * 1e-3:
        raise ValueError(
            "CPU replay of frozen development predictions outside agreement tolerance"
        )
    external = [r for r in audit.values() if r["role"] in {"external", "external_dev"}]
    known = Counter((r["family"], r["role"], r["tier"]) for r in external)
    if sorted(known.values()) != [8, 8, 292, 392]:
        raise ValueError(f"Unexpected final external quality/seen strata {known}")
    preds, times = infer(model, ckpt, external, corrections)
    for r, p in zip(external, preds, strict=True):
        scored.append(make_row(r, r["role"], p))
    if not all(np.isfinite(r["predicted_k"]) and r["published_k"] > 0 for r in scored):
        raise ValueError("Invalid target or prediction")
    write_csv(dest / "scored.csv", scored)
    write_csv(dest / "metric_groups.csv", reduce_rows(scored))
    cost = dict(
        network=name,
        selected_epoch=ckpt["epoch"],
        epochs=len(run["dev_mae_by_epoch"]),
        train_rows=counts["train"],
        dev_rows=len(dev),
        internal_rows=counts["internal"],
        final_external_rows=len(preds),
        train_seconds=run["train_seconds"],
        gpu_charged_seconds=receipt["gpu_wall_seconds"],
        gpu_infer_export_seconds=run["inference_and_export_s"],
        parameter_count=run["parameter_count"],
        best_bytes=(dest / "best.pt").stat().st_size,
        control_rows=len(controls),
        max_cpu_gpu_k_error=control_error,
        final_audit_sha256=digest(AUDIT),
        correction_table_sha256=digest(TABLE),
        **times,
    )
    write_json(dest / "cost.json", cost)
    print(name, "selected epoch", ckpt["epoch"], "scored", len(scored), flush=True)


def overview():
    cost_rows, metric_rows = [], []
    for model in MODELS:
        where = OUT / model
        cost_rows.append(json.loads((where / "cost.json").read_bytes()))
        for row in table(where / "metric_groups.csv"):
            metric_rows.append({"model": model, **row})
    write_csv(OUT / "costs.csv", cost_rows)
    write_csv(OUT / "metrics.csv", metric_rows)
    lines = [
        "# Permeability image regressors",
        "",
        "Training used 3,147 synthetic geometries with published Tier 2 targets. Another 675 geometries formed the development set and 675 the internal group holdout. The 700 external slices stayed outside training and epoch selection. No Tier 1 training labels qualified.",
        "",
        "Each architecture used seed 42, batch size 16 and AdamW with initial learning rate 0.0003. Each response was standardized with training-only mean and standard deviation in the published raw K coordinate. Each checkpoint minimizes development MAE over the recorded epochs. The VGG19 control has the VGG19 convolution stack and a smaller regression head. The separate publisher replay uses the authors' own weights.",
        "",
        "| Model | Best epoch | Parameters | GPU wall seconds charged | Internal K MAE | Internal MAPE | Internal R² | Nonpositive internal predictions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cost in cost_rows:
        m = cost["network"]
        entry = next(
            r
            for r in metric_rows
            if (r["model"], r["dimension"], r["split"]) == (m, "all", "internal")
        )
        lines.append(
            f"| {m} | {cost['selected_epoch']}/{cost['epochs']} | {cost['parameter_count']:,} | {cost['gpu_charged_seconds']:.1f} | {float(entry['mae']):.5g} | {float(entry['mape_pct']):.2f}% | {float(entry['r2']):.4f} | {entry['nonpositive']} |"
        )
    shares = []
    for name in MODELS:
        subset = [
            r for r in table(OUT / name / "scored.csv") if r["split"] == "internal"
        ]
        k = np.array([float(r["published_k"]) for r in subset])
        pred = np.array([float(r["predicted_k"]) for r in subset])
        bottom = np.argsort(k, kind="stable")[:68]
        relative = abs(pred - k) / k
        shares.append(f"{name} {100 * relative[bottom].sum() / relative.sum():.1f}%")
    lines.extend(
        [
            "",
            "Of the 675 internal geometries, the 68 with the smallest published K account for these shares of total absolute percentage error — "
            + ", ".join(shares)
            + ". This is a descriptive breakdown of the frozen holdout.",
        ]
    )
    lines.extend(
        [
            "",
            "All external images were decoded again using the verified publisher-mask corrections and the frozen best checkpoint. Predictions are in published K coordinates. The 392 and 292 external slices in the table share their two parents with the sixteen previously inspected development slices. The eight previously seen slices per parent are reported separately. Foam labels have incomplete solver verification (Tier 2). All carbon labels failed the documented continuity tolerance (Tier 3), so their tabulated errors describe agreement with the released numbers.",
            "",
            "| Model | External parent | Tier | Slices excluding 8 prior cases | MAE | MAPE | R² | MAE log K (positive predictions) | Nonpositive |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in metric_rows:
        if (r["split"], r["dimension"]) == ("external", "parent_id"):
            log = (
                f"{float(r['log_mae_on_positive']):.4f}"
                if r["log_mae_on_positive"]
                else "undefined"
            )
            lines.append(
                f"| {r['model']} | {r['value']} | {r['tier']} | {r['n']} | {float(r['mae']):.5g} | {float(r['mape_pct']):.2f}% | {float(r['r2']):.4f} | {log} | {r['nonpositive']} |"
            )
    lines.extend(
        [
            "",
            "The metric file includes every split with its aggregate, per-folder, per-family and external parent results. MAPE uses all positive published targets. Log-MAE reports its own denominator and uses positive predictions. Raw MAE and R² include nonpositive predictions. The cost table gives training, export, single-thread CPU external inference time and checkpoint bytes. The three workers' original predictions.csv files preserve their earlier external decoding. Use scored.csv and metrics.csv for the final corrected evaluation. [Metrics](metrics.csv) · [Costs](costs.csv)",
            "",
            "To reproduce from this worktree, use a CPU-capable PyTorch and torchvision environment with the restored JPEGs, frozen split and audited release manifests. Each invocation verifies the archived request, receipt, inputs, weights and worker outputs before scoring. The three commands regenerate the combined tables automatically when all model outputs are present.",
            "",
            "```powershell",
            "python scripts/dual_b_neural_report.py small_cnn",
            "python scripts/dual_b_neural_report.py resnet18",
            "python scripts/dual_b_neural_report.py vgg19_control",
            "```",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--inbox", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report(args.model, args.inbox)
    if all((OUT / n / "cost.json").is_file() for n in MODELS):
        overview()
