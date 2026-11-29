"""Reconstruct historical-domain neural field, tap, flux and resistance scores from released bytes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from g7_verify_metrics import (
    DEFAULT_ROOT,
    compare,
    metrics,
    paired_effects,
    read,
    sha,
    tap,
)
from threadpoolctl import threadpool_limits

ROOT = DEFAULT_ROOT


def verify():
    model = ROOT / "reports/g7_models/g6_diagnostic"
    folder = ROOT / "reports/g7_results/g6_diagnostic"
    seal = read(model / "selection.json")
    exported = read(model / "evaluation.json")
    split = ROOT / "data/metadata/g6_split.json"
    if (
        sha(model / "selection.json", True) != exported["selection_sha256"]
        or sha(split, True) != seal["split_sha256"]
    ):
        raise ValueError("Different historical experiment")
    registration = {r["sample_id"]: r for r in read(split)["rows"]}
    cases = {}
    for role, members in exported["labels"].items():
        for key, digest in members.items():
            d = ROOT / "artifacts/g6_reference/labels" / key
            if (
                registration[key]["split"] != role
                or sha(d / "fields.npz") != digest
                or read(d / "result.json")["fields_sha256"] != digest
            ):
                raise ValueError("Unsealed case")
            with np.load(d / "fields.npz") as f:
                p = f["pressure"]
                active = f["active"].astype(bool)
                q = float(f["velocity"][1:3, :, 0].sum(axis=1).mean())
            if p.shape != (40, 32) or q <= 0 or not np.isfinite(q):
                raise ValueError("Invalid coarse numerics")
            cases[key] = p, active, q
    train = [cases[k] for k in seal["train_ids"]]
    fd = {
        "rms_floor": 0.01
        * np.median([np.sqrt(np.mean(p[4:36][a[4:36]] ** 2)) for p, a, _ in train]),
        "resistance_floor": 0.01 * np.median([tap(p) / q for p, _, q in train]),
        "drop_floor": 0.01 * np.median([tap(p) for p, _, _ in train]),
    }
    ix = ["sample_id", "model", "seed"]
    table = pd.read_parquet(folder / "members.parquet").set_index(ix).sort_index()
    ensembles = pd.read_parquet(folder / "ensembles.parquet").set_index(ix).sort_index()
    seen = set()
    err = {}
    eseen = set()
    ee = {}
    for key, (p, active, q) in cases.items():
        compare(
            table,
            (key, "zero", 0),
            metrics(np.zeros_like(p), p, active, q, fd),
            seen,
            err,
        )
    for role, members in exported["labels"].items():
        for model_name in sorted({m["recipe"] for m in seal["members"]}):
            fields = {}
            for seed in [42, 43, 44]:
                path = (
                    ROOT
                    / f"artifacts/g7_models/g6_diagnostic/exports/{model_name}-{seed}-{role}.npz"
                )
                if (
                    sha(path)
                    != exported["export_sha256"][path.relative_to(ROOT).as_posix()]
                ):
                    raise ValueError("Wrong coarse export")
                with np.load(path) as f:
                    ids = f["sample_id"].tolist()
                    if set(ids) != set(members):
                        raise ValueError("Coarse IDs changed")
                    for key, pred in zip(ids, f["pressure"], strict=True):
                        p, a, q = cases[key]
                        fields.setdefault(key, []).append(pred)
                        compare(
                            table,
                            (key, model_name, seed),
                            metrics(pred, p, a, q, fd),
                            seen,
                            err,
                        )
            for key, output in fields.items():
                p, a, q = cases[key]
                x = np.stack(output).astype("f8")
                obs = metrics(x.mean(0), p, a, q, fd)
                obs["drop_spread"] = np.std([tap(v) for v in x], ddof=1)
                obs["core_spread"] = (
                    x[:, 4:36, :][:, a[4:36]].std(axis=0, ddof=1).mean()
                )
                compare(ensembles, (key, model_name, -1), obs, eseen, ee)
    selected = table.reset_index().query("seed>0 or model=='zero'").set_index(ix)
    if set(selected.index) != seen or set(ensembles.index) != eseen:
        raise ValueError("Incomplete raw validation")
    contrasts = paired_effects(
        pd.read_csv(folder / "paired_effects.csv"), registration, table
    )
    return {
        "role": "historical diagnostic only",
        "historical_cases": len(cases),
        "selected_models": len(seal["members"]),
        "paired_primary_contrasts": contrasts,
        "member_and_zero_rows": len(seen),
        "ensemble_rows": len(eseen),
        "numeric_values": len(err) * len(seen) + len(ee) * len(eseen),
        "largest_differences": err,
        "ensemble_largest_differences": ee,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    with threadpool_limits(1):
        args.output.write_text(
            json.dumps(verify(), indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
