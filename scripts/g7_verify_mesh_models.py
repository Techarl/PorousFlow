"""Rescore the exact same archived predictor bytes against both native discretizations."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from g7_verify_metrics import CORE, DEFAULT_ROOT, metrics, paired_effects, sha, tap
from threadpoolctl import threadpool_limits

ROOT = DEFAULT_ROOT
SCORES = [
    "core_rmse",
    "core_rel",
    "full_rmse",
    "drop_abs",
    "drop_rel",
    "R_abs",
    "R_rel",
]


def read(path):
    return json.loads(path.read_bytes())


def reference(level, mask, key, registered):
    folder = ROOT / level["folder"]
    result = read(folder / "result.json")
    if (
        result["id"] != key
        or result["status"] != level["status"]
        or result["mask_sha256"] != registered["mask_sha256"]
    ):
        raise ValueError("Mesh-level target identity or eligibility changed")
    if result["status"] != "passed":
        return None
    path = folder / "fields.npz"
    if (
        sha(path) != level["fields_sha256"]
        or result["fields_sha256"] != level["fields_sha256"]
    ):
        raise ValueError("Reference data differ from refinement receipt")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["solid"], mask)
        p = f["pressure"]
        a = f["active"]
        q = float(f["Q_faces"][-1])
    np.testing.assert_allclose(
        [tap(p), q, tap(p) / q],
        [result["drop"], result["Q"], result["R"]],
        rtol=1e-9,
        atol=1e-15,
    )
    return p, a, q


def verify(refined):
    out = ROOT / "reports/g7_mesh_models/all"
    model = ROOT / "reports/g7_models/native"
    seal = read(model / "selection.json")
    audit = read(model / "evaluation.json")
    if (
        sha(model / "selection.json", True) != audit["selection_sha256"]
        or seal["heldout_labels_opened"] != 0
    ):
        raise ValueError("Predictions do not belong to the sealed selection")
    split = ROOT / seal["split_path"]
    catalog = {r["id"]: r for r in read(split)["rows"]}
    finer = read(refined)
    if finer["split_sha256_lf"] not in (
        sha(split, True),
        sha(ROOT / "data/metadata/g7_split.json", True),
    ):
        raise ValueError("Unknown secondary reference enrollment")
    tag = "expanded" if "expanded" in split.name else "initial"
    limits = read(ROOT / f"reports/g7_native_baselines/{tag}/fit.json")["fit"]["simple"]
    eligible = pd.read_csv(out / "eligibility.csv").set_index("sample_id")
    table = pd.read_parquet(out / "paired_fields.parquet")
    if not eligible.index.is_unique or set(eligible.index) != {
        r["id"] for r in finer["rows"]
    }:
        raise ValueError("Missing registered geometry in mesh comparison")
    targets = {}
    for r in finer["rows"]:
        k = r["id"]
        meta = catalog[k]
        path = ROOT / meta["mask_path"]
        if sha(path) != meta["mask_sha256"] or r["mask_sha256"] != meta["mask_sha256"]:
            raise ValueError("Wrong native mask")
        solid = np.pad(np.load(path), ((16, 16), (0, 0)))
        observed = eligible.loc[k]
        values = {j: reference(r["levels"][str(j)], solid, k, meta) for j in (2, 4)}
        both = all(x is not None for x in values.values())
        if bool(observed.eligible_both) != both:
            raise ValueError("Eligibility mismatch")
        if not both:
            continue
        targets[k] = values
        p2, a2, q2 = values[2]
        p4, a4, q4 = values[4]
        support = (a2 & a4)[CORE]
        p = p2[CORE][support]
        f = p4[CORE][support]
        r2 = tap(p2) / q2
        r4 = tap(p4) / q4
        np.testing.assert_allclose(
            [observed.R_change, observed.core_pressure_change],
            [(r2 - r4) / r4, np.linalg.norm(p - f) / np.linalg.norm(f)],
            rtol=1e-9,
            atol=1e-14,
        )
    index = ["sample_id", "model", "seed", "target_factor"]
    indexed = table[table.seed.isin([42, 43, 44])].set_index(index).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("Repeated mesh result")
    checks = set()
    fields = 0
    maxerr = np.zeros(len(SCORES))
    for name, digest in audit["export_sha256"].items():
        file = ROOT / name
        if sha(file) != digest:
            raise ValueError("Changed prediction file")
        model_name, seed, role = re.fullmatch(
            r"(.+)-(42|43|44)-(.+)", file.stem
        ).groups()
        with np.load(file) as archive:
            ids = archive["sample_id"].tolist()
            if set(ids) != set(audit["labels"][role]):
                raise ValueError("Prediction IDs changed")
            for k, pred in zip(ids, archive["pressure"], strict=True):
                if k not in targets:
                    continue
                fields += 1
                for factor in (2, 4):
                    key = (k, model_name, int(seed), factor)
                    p, a, q = targets[k][factor]
                    got = metrics(pred, p, a, q, limits)
                    expected = np.array([got[m] for m in SCORES])
                    have = indexed.loc[key, SCORES].to_numpy(dtype="f8")
                    np.testing.assert_allclose(have, expected, rtol=2e-9, atol=3e-15)
                    maxerr = np.maximum(maxerr, np.abs(have - expected))
                    checks.add(key)
    if checks != set(indexed.index) or len(checks) != 2 * fields:
        raise ValueError("Different prediction membership across the two target meshes")
    contrasts = pd.read_csv(out / "paired_effects.csv")
    rows = 0
    for factor in (2, 4):
        part = table[table.target_factor == factor].set_index(index[:3]).sort_index()
        rows += paired_effects(
            contrasts[contrasts.target_factor == factor], catalog, part
        )
    return {
        "prediction_selection_sha256": audit["selection_sha256"],
        "refinement_receipt_sha256_lf": sha(refined, True),
        "registered_cases": len(eligible),
        "paired_passing_cases": len(targets),
        "sealed_prediction_files_hashed": len(audit["export_sha256"]),
        "identical_prediction_arrays_scored_twice": fields,
        "paired_member_mesh_rows": len(checks),
        "per_geometry_metric_values": len(checks) * len(SCORES),
        "max_abs_difference": dict(zip(SCORES, maxerr, strict=True)),
        "verified_primary_paired_intervals": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        result = verify(args.refined)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
