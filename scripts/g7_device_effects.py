"""Check the two primary conclusions under CPU FP32 inference with the released network weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from g7_models import infer
from g7_verify_metrics import CORE, DEFAULT_ROOT, read, sha, tap
from g7_verify_statistics import cluster_weights
from threadpoolctl import threadpool_limits

ROOT = DEFAULT_ROOT
ARMS = ("fill_drop", "sdf_drop", "fill_mixed")


def bounds(table, metric, arm, device):
    wide = table.pivot(
        index=["group_id", "sample_id", "seed"],
        columns="recipe",
        values=f"{device}_{metric}",
    )
    change = (wide[arm] - wide["fill_drop"]).unstack("seed")
    groups = change.index.get_level_values("group_id")
    by = change.mean(axis=1).groupby(groups).agg(["sum", "size"])
    deltas = change.mean(axis=0).loc[[42, 43, 44]].to_numpy()
    lo = hi = np.nan
    if len(by) > 1:
        count = cluster_weights(len(by))
        draws = (count @ by["sum"].to_numpy()) / (count @ by["size"].to_numpy())
        lo, hi = np.quantile(draws, [0.025, 0.975])
    return change.to_numpy().mean(), deltas, lo, hi


def weak_response_case(frame):
    worst = frame.loc[frame.field_rel_reference_active_core_L2.idxmax()]
    folder = ROOT / "artifacts/g7_reference/labels" / worst.sample_id
    with np.load(folder / "fields.npz") as f:
        p = f["pressure"]
        active = f["active"][CORE]
        response = np.sqrt(np.mean(p[CORE][active] ** 2))
    ordinary = worst.gpu_core_rmse / response
    return {
        "sample_id": worst.sample_id,
        "recipe": worst.recipe,
        "seed": int(worst.seed),
        "population": worst.population,
        "true_drop": tap(p),
        "reference_active_core_rms": response,
        "gpu_core_relative_error": ordinary,
        "device_difference_over_true_core_norm": worst.field_rel_reference_active_core_L2,
        "device_difference_over_gpu_core_prediction_error": worst.field_rel_reference_active_core_L2
        / ordinary,
    }


def run(out):
    reports = ROOT / "reports/g7_models/native"
    sel = read(reports / "selection.json")
    ev = read(reports / "evaluation.json")
    if (
        sha(ROOT / "reports/g7_confirmation_lock.json", True)
        != ev["confirmation_sha256"]
        or sha(reports / "selection.json", True) != ev["selection_sha256"]
    ):
        raise ValueError("Complete sealed native evaluation required")
    split = ROOT / sel["split_path"]
    if sha(split, True) != sel["split_sha256"]:
        raise ValueError("Different panel")
    catalog = {r["id"]: r for r in read(split)["rows"]}
    diff = []
    reference = {}
    fit = read(ROOT / "reports/g7_native_baselines/expanded/fit.json")["fit"]["simple"]
    for role, reg in ev["labels"].items():
        for key, h in reg.items():
            item = catalog[key]
            folder = ROOT / "artifacts/g7_reference/labels" / key
            if (
                sha(folder / "fields.npz") != h
                or sha(ROOT / item["mask_path"]) != item["mask_sha256"]
            ):
                raise ValueError("Different inputs")
            with np.load(folder / "fields.npz") as f:
                mask = np.pad(np.load(ROOT / item["mask_path"]), ((16, 16), (0, 0)))
                np.testing.assert_array_equal(mask, f["solid"])
                reference[key] = (mask, f["active"][CORE], f["pressure"])
    cpu_dev = read(reports / "development_exports.json")
    if cpu_dev["selection_sha256"] != ev["selection_sha256"]:
        raise ValueError("Different pre-confirmation CPU export")
    for member in sel["members"]:
        arm = member["recipe"]
        seed = member["seed"]
        if arm not in ARMS:
            continue
        checkpoint = ROOT / member["checkpoint"]
        if sha(checkpoint) != member["weights_sha256"]:
            raise ValueError("Wrong pressure network")
        for role, targets in ev["labels"].items():
            name = f"{arm}-{seed}-{role}.npz"
            path = f"artifacts/g7_models/native/exports/{name}"
            if sha(ROOT / path) != ev["export_sha256"][path]:
                raise ValueError("Wrong GPU archive")
            with np.load(ROOT / path) as f:
                ids = f["sample_id"].tolist()
                gpu = f["pressure"]
            if set(ids) != set(targets):
                raise ValueError("Wrong cohort")
            if role in ("train", "dev"):
                cp = f"artifacts/g7_models/native/development_exports/{name}"
                if sha(ROOT / cp) != cpu_dev["export_sha256"][cp]:
                    raise ValueError("Wrong CPU archive")
                with np.load(ROOT / cp) as f:
                    if f["sample_id"].tolist() != ids:
                        raise ValueError("Different CPU row order")
                    cpu = f["pressure"]
            else:
                cpu = infer(
                    checkpoint, [reference[k][0] for k in ids], device="cpu", batch=4
                )
            for key, c, g in zip(ids, cpu, gpu, strict=True):
                c, g = c.astype("f8"), g.astype("f8")
                _, active, p = reference[key]
                cp, gp = map(tap, (c, g))
                truth = tap(p)
                delta = c - g
                peak = np.max(np.abs(g))
                pop = (
                    role + "/" + catalog[key]["family"] if role == "real_dev" else role
                )
                diff.append(
                    {
                        "sample_id": key,
                        "group_id": catalog[key]["group_id"],
                        "population": pop,
                        "recipe": arm,
                        "seed": seed,
                        "cpu_drop_abs": abs(cp - truth),
                        "gpu_drop_abs": abs(gp - truth),
                        "cpu_core_rmse": np.sqrt(
                            np.mean((c[CORE][active] - p[CORE][active]) ** 2)
                        ),
                        "gpu_core_rmse": np.sqrt(
                            np.mean((g[CORE][active] - p[CORE][active]) ** 2)
                        ),
                        "field_max_abs": np.max(np.abs(delta)),
                        "field_rel_gpu_peak": np.max(np.abs(delta)) / peak,
                        "field_rel_reference_active_core_L2": np.linalg.norm(
                            delta[CORE][active]
                        )
                        / np.linalg.norm(p[CORE][active]),
                        "device_drop_difference_abs": abs(cp - gp),
                        "device_drop_difference_rel_truth": abs(cp - gp)
                        / max(abs(truth), fit["drop_floor"]),
                        "device_changes_predicted_drop_sign": bool(
                            np.sign(cp) != np.sign(gp)
                        ),
                    }
                )
    frame = pd.DataFrame(diff)
    effects = []
    for pop, rows in frame.groupby("population"):
        for candidate in ARMS[1:]:
            for metric in ("core_rmse", "drop_abs"):
                a, sa, a0, a1 = bounds(rows, metric, candidate, "gpu")
                b, sb, b0, b1 = bounds(rows, metric, candidate, "cpu")
                effects.append(
                    {
                        "population": pop,
                        "candidate": candidate,
                        "metric": metric,
                        "cases": rows.sample_id.nunique(),
                        "gpu_paired_delta": a,
                        "cpu_paired_delta": b,
                        "cpu_minus_gpu_delta": b - a,
                        "gpu_low95": a0,
                        "gpu_high95": a1,
                        "cpu_low95": b0,
                        "cpu_high95": b1,
                        "mean_direction_changed": bool(np.sign(a) != np.sign(b)),
                        "member_direction_changes": int(
                            np.count_nonzero(np.sign(sa) != np.sign(sb))
                        ),
                        "registered_favorable_decision_changed": bool(
                            ((sa < 0).all() and a1 < 0) != ((sb < 0).all() and b1 < 0)
                        ),
                    }
                )
    comp = pd.DataFrame(effects)
    out.mkdir(exist_ok=True, parents=True)
    comp.to_csv(out / "paired_impact.csv", index=False)
    frame.to_parquet(out / "device_cases.parquet", index=False)
    summary = {
        "comparison": "Original archived GPU execution vs CPU FP32. Reused sealed CPU train/development exports, all other roles freshly inferred with the same checkpoints and binary masks in batches of four.",
        "source_selection_sha256": ev["selection_sha256"],
        "cases": frame.sample_id.nunique(),
        "member_cases": len(frame),
        "only_primary_model_recipes": list(ARMS),
        "paired_endpoints": len(comp),
        "paired_mean_direction_changes": int(comp.mean_direction_changed.sum()),
        "paired_seed_direction_changes": int(comp.member_direction_changes.sum()),
        "registered_favorable_decision_changes": int(
            comp.registered_favorable_decision_changed.sum()
        ),
        "predicted_drop_sign_changes": int(
            frame.device_changes_predicted_drop_sign.sum()
        ),
        "peak_tolerance_exceedances": int((frame.field_rel_gpu_peak > 1e-4).sum()),
        "metric_quantiles_median_p95_max": {
            k: frame[k].quantile([0.5, 0.95, 1]).tolist()
            for k in (
                "field_max_abs",
                "field_rel_gpu_peak",
                "field_rel_reference_active_core_L2",
                "device_drop_difference_abs",
                "device_drop_difference_rel_truth",
            )
        },
    }
    summary["weakest_precision_relative_to_reference"] = weak_response_case(frame)
    primary = comp[comp.population.isin(["test_id", "test_family", "test_porosity"])]
    summary["registered_confirmation_endpoints"] = len(primary)
    summary["registered_confirmation_mean_direction_changes"] = int(
        primary.mean_direction_changed.sum()
    )
    summary["registered_confirmation_favorable_decision_changes"] = int(
        primary.registered_favorable_decision_changed.sum()
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/g7_device_impact"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run(args.output)
