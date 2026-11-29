"""Verify archived CUDA precision comparisons by rebuilding single-case CPU fields on sealed weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from g7_models import infer
from g7_verify_cpu import drop
from g7_verify_metrics import DEFAULT_ROOT as ROOT, read, sha
from threadpoolctl import threadpool_limits

INDEX = ["role", "recipe", "seed", "sample_id", "candidate", "reference"]
COLS = [
    "max_abs",
    "reference_peak",
    "max_over_reference_peak",
    "abs_drop_difference",
    "abs_R_difference",
    "drop_difference_over_floored_truth",
]
THRESHOLD = 1e-4


def index(path):
    table = pd.read_csv(path).set_index(INDEX).sort_index()
    if not table.index.is_unique:
        raise ValueError("Duplicate precision case")
    return table


def compare(table, keys, x, y, drops, floor):
    a, b = x.astype("f8"), y.astype("f8")
    maximum = np.max(np.abs(a - b), axis=(1, 2))
    peak = np.max(np.abs(b), axis=(1, 2))
    err = np.abs(drop(a) - drop(b))
    ratio = maximum / peak
    per_case = np.column_stack(
        [maximum, peak, ratio, err, err / 32e-6, err / np.maximum(np.abs(drops), floor)]
    )
    part = table.loc[keys]
    np.testing.assert_allclose(
        part[COLS].to_numpy(dtype="f8"), per_case, rtol=1e-10, atol=1.1e-16
    )
    np.testing.assert_array_equal(part.exceeds_registered_limit, ratio > THRESHOLD)
    return per_case


def verify():
    report = ROOT / "reports/g7_models/native"
    folder = report / "precision"
    rec = read(folder / "receipt.json")
    ev = read(report / "evaluation.json")
    selection = read(report / "selection.json")
    if (
        rec["confirmation_sha256"]
        != sha(ROOT / "reports/g7_confirmation_lock.json", True)
        or rec["primary_export_receipt_sha256"] != sha(report / "evaluation.json", True)
        or rec["threshold_max_pixel_over_comparison_reference_peak"] != THRESHOLD
        or rec["original_export_replaced"]
    ):
        raise ValueError("Mismatched precision or confirmation record")
    for name, signature in rec["extra_export_sha256"].items():
        if sha(ROOT / name) != signature:
            raise ValueError(f"Changed numerical precision evidence {name}")
    case_table, probes = (
        index(folder / "cohort_cases.csv"),
        index(folder / "probe_cases.csv"),
    )
    split = ROOT / selection["split_path"]
    if sha(split, True) != selection["split_sha256"]:
        raise ValueError("Foreign geometry catalog")
    catalog = {r["id"]: r for r in read(split)["rows"]}
    masks, response = {}, {}
    for ids in ev["labels"].values():
        for key, h in ids.items():
            case = ROOT / "artifacts/g7_reference/labels" / key / "fields.npz"
            mask = ROOT / catalog[key]["mask_path"]
            if sha(mask) != catalog[key]["mask_sha256"] or sha(case) != h:
                raise ValueError("Different geometry or reference")
            with np.load(case) as f:
                masks[key] = np.pad(np.load(mask), ((16, 16), (0, 0)))
                np.testing.assert_array_equal(masks[key], f["solid"])
                response[key] = drop(f["pressure"].astype("f4"))
    pairs = [("cpu1", "original"), ("cpu1", "strict8"), ("strict8", "original")]
    verified = {pair: [] for pair in pairs}
    probe_checks = set()
    results = ROOT / "artifacts/g7_models/native"
    for m in selection["members"]:
        recipe, seed = m["recipe"], m["seed"]
        ck = ROOT / m["checkpoint"]
        if sha(ck) != m["weights_sha256"]:
            raise ValueError("Modified checkpoint")
        state = torch.load(ck, map_location="cpu", weights_only=True)
        floor = state["scale"] * m["scale_info"]["eval_floor"]
        for role, ids in ev["labels"].items():
            if role in rec["probes"]:
                k = rec["probes"][role]
                file = results / "precision" / f"probe-{recipe}-{seed}-{role}.npz"
                with np.load(file) as f:
                    np.testing.assert_array_equal(f["sample_id"], [k])
                    for pair in probes.xs((role, recipe, seed, k)).index.tolist():
                        key = (role, recipe, seed, k, *pair)
                        compare(
                            probes, [key], f[pair[0]], f[pair[1]], [response[k]], floor
                        )
                        probe_checks.add(key)
            if recipe not in rec["cohort_recipes"]:
                continue
            basename = f"{recipe}-{seed}-{role}.npz"
            raw = results / "exports" / basename
            if sha(raw) != ev["export_sha256"][raw.relative_to(ROOT).as_posix()]:
                raise ValueError("Modified original predictions")
            with (
                np.load(raw) as a,
                np.load(results / "precision" / ("strict-" + basename)) as b,
            ):
                np.testing.assert_array_equal(a["sample_id"], b["sample_id"])
                order = a["sample_id"].tolist()
                if set(order) != set(ids) or len(order) != len(ids):
                    raise ValueError("Precision sample membership changed")
                values = {"original": a["pressure"], "strict8": b["pressure"]}
            values["cpu1"] = infer(ck, [masks[k] for k in order], device="cpu", batch=1)
            truths = [response[k] for k in order]
            for pair in pairs:
                keys = [(role, recipe, seed, k, *pair) for k in order]
                data = compare(
                    case_table, keys, values[pair[0]], values[pair[1]], truths, floor
                )
                verified[pair].append(data)
    if set(probes.index) != probe_checks:
        raise ValueError("Missing raw precision probes")
    result = {}
    for pair, values in verified.items():
        arr = np.concatenate(values)
        if len(arr) != len(case_table.xs(pair, level=("candidate", "reference"))):
            raise ValueError("Incomplete archived precision cohort")
        result[" vs ".join(pair)] = {
            "member_cases": len(arr),
            "above_threshold": int((arr[:, 2] > THRESHOLD).sum()),
            "median_p95_max_over_reference_peak": np.quantile(
                arr[:, 2], [0.5, 0.95, 1.0]
            ).tolist(),
            "max_abs_field": arr[:, 0].max(),
            "max_abs_drop": arr[:, 3].max(),
            "max_abs_R": arr[:, 4].max(),
            "max_drop_over_floored_truth": arr[:, 5].max(),
        }
    return {
        "source_confirmation_sha256": rec["confirmation_sha256"],
        "threshold": THRESHOLD,
        "raw_gpu_probe_comparisons": len(probe_checks),
        "verified_cohort_comparisons": sum(x["member_cases"] for x in result.values()),
        "recomputed_columns_per_comparison": len(COLS) + 1,
        "cohort": result,
        "strict_cuda_archives_hashed": len(rec["extra_export_sha256"]),
        "cpu_forward_batch": 1,
        "fresh_cuda_forwards": 0,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        output = verify()
    args.output.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
