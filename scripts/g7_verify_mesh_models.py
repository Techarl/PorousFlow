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


def verify_fit_reference(refined):
    document = read(refined)
    paths = (ROOT / "data/metadata").glob("g7_split*.json")
    matches = [path for path in paths if sha(path, True) == document["split_sha256_lf"]]
    if not matches:
        raise ValueError("Unknown refined development split")
    catalog = {
        r["id"]: r for r in read(matches[0])["rows"] if r["split"] in ("train", "dev")
    }
    if {r["id"] for r in document["rows"]} != set(catalog) or len(catalog) != len(
        document["rows"]
    ):
        raise ValueError("Expected the complete training and development subset only")
    counts = {}
    comparisons = []
    for row in document["rows"]:
        key = row["id"]
        meta = catalog[key]
        if row["split"] != meta["split"] or row["mask_sha256"] != meta["mask_sha256"]:
            raise ValueError("Different geometry in refined reference")
        path = ROOT / meta["mask_path"]
        if sha(path) != meta["mask_sha256"]:
            raise ValueError("Modified pressure domain")
        mask = np.pad(np.load(path), ((16, 16), (0, 0)))
        coarse = reference(row["levels"]["2"], mask, key, meta)
        fine = reference(row["levels"]["4"], mask, key, meta)
        pair = "/".join(
            [meta["split"], row["levels"]["2"]["status"], row["levels"]["4"]["status"]]
        )
        counts[pair] = counts.get(pair, 0) + 1
        if coarse is None or fine is None:
            continue
        p, a2, q2 = coarse
        f, a4, q4 = fine
        core = (a2 & a4)[CORE]
        left = p[CORE][core]
        right = f[CORE][core]
        changes = [
            (tap(p) / q2) / (tap(f) / q4) - 1,
            np.linalg.norm(left - right) / np.linalg.norm(right),
        ]
        expected = row["changes"]["2_to_4"]
        np.testing.assert_allclose(
            changes,
            [expected["R_relative_change"], expected["common_core_relative_L2"]],
            rtol=1e-8,
            atol=2e-15,
        )
        if expected["below_five_percent"] != bool(max(abs(x) for x in changes) <= 0.05):
            raise ValueError("Incorrect mesh sensitivity flag")
        comparisons.append(changes)
    changes = np.abs(comparisons)
    return {
        "scope": "Training and development only",
        "source_receipt_sha256_lf": sha(refined, True),
        "split_sha256_lf": document["split_sha256_lf"],
        "attempted": len(catalog),
        "gate_status_pairs": counts,
        "double_passes": len(changes),
        "double_passes_above_five_percent": int((changes.max(1) > 0.05).sum()),
        "p95_abs_resistance_change_and_pressure_relative_L2": np.quantile(
            changes, 0.95, axis=0
        ).tolist(),
    }


def verify_dev_trigger(refined):
    ref = verify_fit_reference(refined)
    model = ROOT / "reports/g7_models/native"
    expected = read(model / "reference_sensitivity_decision.json")
    dev_export = read(model / "development_exports.json")
    if (
        sha(refined, True) != expected["x4_fit_receipt_sha256"]
        or dev_export["selection_sha256"] != expected["selection_sha256"]
    ):
        raise ValueError("Invalid numerical decision or CPU export receipt")
    seal = read(model / "selection.json")
    catalog = {r["id"]: r for r in read(ROOT / seal["split_path"])["rows"]}
    by_id = {}
    for row in read(refined)["rows"]:
        if row["split"] != "dev" or any(
            row["levels"][j]["status"] != "passed" for j in ("2", "4")
        ):
            continue
        k = row["id"]
        v = catalog[k]
        mask = np.pad(np.load(ROOT / v["mask_path"]), ((16, 16), (0, 0)))
        by_id[k] = [reference(row["levels"][j], mask, k, v) for j in ("2", "4")]
    scores = {}
    arms = ("fill_drop", "sdf_drop", "fill_mixed")
    for arm in arms:
        errors = []
        for seed in (42, 43, 44):
            name = (
                f"artifacts/g7_models/native/development_exports/{arm}-{seed}-dev.npz"
            )
            if sha(ROOT / name) != dev_export["export_sha256"][name]:
                raise ValueError("CPU predictions changed")
            with np.load(ROOT / name) as f:
                keys = f["sample_id"].tolist()
                if set(keys) != set(seal["dev_ids"]):
                    raise ValueError("Foreign development prediction IDs")
                for k, field in zip(keys, f["pressure"].astype("f8"), strict=True):
                    if k not in by_id:
                        continue
                    case = []
                    for p, a, _ in by_id[k]:
                        residual = (p[CORE] - field[CORE])[a[CORE]]
                        case.append(
                            [np.sqrt(np.mean(residual**2)), abs(tap(field) - tap(p))]
                        )
                    errors.append(case)
        if len(errors) != len(by_id) * 3:
            raise ValueError("Missing seed/case crossing")
        scores[arm] = np.mean(errors, axis=0)
    # Rows are reference factors 2 and 4. Columns are core RMSE and drop MAE.
    shift = max(np.abs(v[1] / v[0] - 1).max() for v in scores.values())
    reversals = []
    for m, metric in enumerate(("core_rmse", "drop_abs")):
        for arm in arms[1:]:
            d = (scores[arm] / scores[arms[0]] - 1)[:, m]
            if d[0] * d[1] < 0 and max(abs(d)) >= 0.05:
                reversals.append((arm, metric))
    incidence = ref["double_passes_above_five_percent"] / ref["double_passes"]
    np.testing.assert_allclose(
        [shift, incidence],
        [
            expected["max_neural_dev_absolute_error_fraction_shift"],
            expected["fraction_over_mesh_gate"],
        ],
        rtol=2e-6,
        atol=2e-10,
    )
    if sorted(reversals) != sorted(
        (a[0], a[1]) for a in expected["qualifying_reversals"]
    ):
        raise ValueError("Different qualifying development mesh reversals")
    trigger = bool(incidence >= 0.20 and (shift >= 0.10 or reversals))
    if trigger != expected["trigger"]:
        raise ValueError("Different matched-target refitting decision")
    return {
        "scope": "Three primary recipes on the presealed development exports",
        "paired_development_geometries": len(by_id),
        "member_geometry_fields": len(by_id) * 9,
        "fraction_over_mesh_gate": incidence,
        "max_absolute_endpoint_fraction_shift": float(shift),
        "distance_to_relative_shift_trigger": float(0.10 - shift),
        "qualifying_reversals": reversals,
        "matched_target_refit_trigger": trigger,
    }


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
    supported = {}
    for r in finer["rows"]:
        k = r["id"]
        meta = catalog[k]
        path = ROOT / meta["mask_path"]
        if sha(path) != meta["mask_sha256"] or r["mask_sha256"] != meta["mask_sha256"]:
            raise ValueError("Wrong native mask")
        solid = np.pad(np.load(path), ((16, 16), (0, 0)))
        observed = eligible.loc[k]
        values = {
            int(level): reference(record, solid, k, meta)
            for level, record in r["levels"].items()
        }
        both = all(values[level] is not None for level in (2, 4))
        highest = max(values)
        if int(observed.finest_attempt) != highest:
            raise ValueError(
                "Finest resolution in eligibility differs from stored arrays"
            )
        if bool(observed.eligible_both) != both:
            raise ValueError("Eligibility mismatch")
        accepted = False
        for grid in sorted(values):
            previous = grid // 2
            if (
                previous not in values
                or values[previous] is None
                or values[grid] is None
            ):
                continue
            p, a, q = values[previous]
            finer_p, finer_a, finer_q = values[grid]
            support = (a & finer_a)[CORE]
            left = p[CORE][support]
            right = finer_p[CORE][support]
            R_change = (tap(p) / q) / (tap(finer_p) / finer_q) - 1
            core_change = np.linalg.norm(left - right) / np.linalg.norm(right)
            if grid == 4:
                np.testing.assert_allclose(
                    [observed.R_change, observed.core_pressure_change],
                    [R_change, core_change],
                    rtol=1e-9,
                    atol=1e-14,
                )
            if grid == highest:
                accepted = bool(both and max(abs(R_change), core_change) <= 0.05)
        if bool(observed.finest_pair_supported) != accepted:
            raise ValueError("Raw finest consecutive pressure/resistance gate differs")
        if both:
            targets[k] = values
        if accepted:
            supported[k] = highest
    index = ["sample_id", "model", "seed", "target_factor"]
    indexed = table[table.seed.isin([42, 43, 44])].set_index(index).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("Repeated mesh result")
    finest = pd.read_parquet(out / "finest_supported_fields.parquet")
    finest = finest[finest.seed.isin([42, 43, 44])].set_index(index).sort_index()
    if not finest.index.is_unique:
        raise ValueError("Duplicate finest-reference model prediction")
    finest_checks = set()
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
                grids = {2, 4}
                if k in supported:
                    grids.add(supported[k])
                for factor in sorted(grids):
                    key = (k, model_name, int(seed), factor)
                    p, a, q = targets[k][factor]
                    got = metrics(pred, p, a, q, limits)
                    expected = np.array([got[m] for m in SCORES])
                    if factor <= 4:
                        have = indexed.loc[key, SCORES].to_numpy(dtype="f8")
                        np.testing.assert_allclose(
                            have, expected, rtol=2e-9, atol=3e-15
                        )
                        maxerr = np.maximum(maxerr, np.abs(have - expected))
                        checks.add(key)
                    if supported.get(k) == factor:
                        have = finest.loc[key, SCORES].to_numpy(dtype="f8")
                        np.testing.assert_allclose(
                            have, expected, rtol=2e-9, atol=3e-15
                        )
                        finest_checks.add(key)
    if finest_checks != set(finest.index):
        raise ValueError("Different case or mesh in finest-pair sensitivity")
    if checks != set(indexed.index) or len(checks) != 2 * fields:
        raise ValueError("Different prediction membership across the two target meshes")
    contrasts = pd.read_csv(out / "paired_effects.csv")
    rows = 0
    for factor in (2, 4):
        part = table[table.target_factor == factor].set_index(index[:3]).sort_index()
        rows += paired_effects(
            contrasts[contrasts.target_factor == factor], catalog, part
        )
    finest_contrasts = paired_effects(
        pd.read_csv(out / "finest_supported_effects.csv"),
        catalog,
        finest.reset_index().set_index(index[:3]).sort_index(),
    )
    return {
        "finest_supported_levels": {
            str(factor): sum(x == factor for x in supported.values())
            for factor in sorted(set(supported.values()))
        },
        "finest_supported_cases": len(supported),
        "verified_finest_member_values": len(finest_checks) * len(SCORES),
        "verified_finest_paired_intervals": finest_contrasts,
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
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Verify paired train and development references before opening locked predictions",
    )
    parser.add_argument(
        "--verify-dev-trigger",
        action="store_true",
        help="Recompute the development-only x2/x4 refitting decision from sealed CPU exports",
    )
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.verify_dev_trigger:
            result = verify_dev_trigger(args.refined)
        elif args.fit_only:
            result = verify_fit_reference(args.refined)
        else:
            result = verify(args.refined)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
