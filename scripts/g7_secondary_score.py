"""Evaluate frozen predictions against qualified secondary native TRT fields and the original MAC fields."""

import argparse
import itertools
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import g7_native_trt_report as original
import g7_secondary_accounting as a
import numpy as np
import pandas as pd
from g7_geometry_predict import load_baselines, predict_mask
from g7_kinetic_gpu_queue import inspect_terminal
from g7_native_data import FIX, read_case
from g7_refinement_receipt import folder_for
from g7_scoring import port_active
from g7_trt_model_compare import Target, check_tags, gauged, rms_metrics, score
from threadpoolctl import threadpool_limits

RECIPES = ("fill_drop", "fill_mixed", "sdf_drop")
SEEDS = (42, 43, 44)
EVAL_HASH = "d94c1c5f566f83c615143d4de587233f848291eea65a92c107b61d24d113766b"
METRICS = (
    "core_rmse",
    "core_relative_l2",
    "core_rel_floored",
    "absolute_drop",
    "relative_drop",
    "drop_rel_floored",
    "absolute_R",
    "relative_R",
    "R_rel_floored",
)


def trt(folder, row, h, mode):
    dispatch = inspect_terminal(folder)
    entry = a.verify_stamp(folder / "result.json", dispatch, mode)
    if entry["id"] != row["id"] or entry["H"] != h:
        raise ValueError("Wrong geometry or mesh")
    if dispatch["status"] != "passed":
        return dispatch["status"], None
    worker = a.read(folder / "worker.json")
    comparison = a.read(folder / "comparison.json")
    job = a.read(folder / "job.json")
    if (
        not dispatch["numerically_passed"]
        or not comparison["passed"]
        or comparison["worker_sha256"] != a.sha(folder / "worker.json")
        or not (
            job["secondary_accounting"]
            == comparison["secondary_accounting"]
            == dispatch["secondary_accounting"]
        )
        or worker["kinetic_status"] != worker["status"]
        or worker["status"] != "passed"
        or worker["drive_fraction"] != 1
        or worker["common_equivalent_density_excursion"] >= 0.01
        or worker["common_mach"] >= 0.03
        or worker["Q_center_downstream_tap"] <= 0
        or job["row"]["id"] != row["id"]
        or job["H"] != h
    ):
        raise ValueError("Incorrect qualified scientific receipt")
    check_tags(worker["code_and_protocol_sha256_lf"])
    check_tags(a.read(folder / "environment.json")["sources"])
    # The original conservative restriction, raw rho reconstruction, flux and eight-window checks
    # receive the signed secondary envelope verified above instead of the control-only envelope.
    with patch.object(original, "kinetic_result", return_value=worker):
        _, value = original.value(folder, row, h, True)
    if value is None:
        raise ValueError("Passing worker lacks eligible raw fields")
    p, active, r = value
    solid = np.pad(
        np.load(a.ROOT / row["mask_path"], allow_pickle=False), ((16, 16), (0, 0))
    )
    np.testing.assert_array_equal(active, port_active(solid, True))
    with np.load(folder / "fields.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(
            f["active"], active.repeat(h // 128, 0).repeat(h // 128, 1)
        )
    if min(r["Q"], r["drop"]) <= 0 or r["Q_command"] != FIX.imposed_flux:
        raise ValueError("Inconsistent measured reference Q or imposed fixture Q")
    return "passed", Target(p, active, r["Q"], r["drop"], r["R"])


def predictions(row, simple, shape, evaluation):
    path = a.ROOT / row["mask_path"]
    if a.sha(path) != row["mask_sha256"]:
        raise ValueError("Mask identity mismatch")
    baseline = predict_mask(path, simple, shape)
    if baseline["geometry_sha256"] != row["mask_sha256"]:
        raise ValueError("Baseline geometry mismatch")
    fit = a.read(a.ROOT / "reports/g7_native_baselines/expanded/fit.json")
    for kind in ("linear_pressure", "pod_pressure"):
        yield (
            kind,
            0,
            gauged(baseline[kind]),
            "sealed_geometry_baseline",
            fit["weights_sha256"],
        )
    for recipe, seed in itertools.product(RECIPES, SEEDS):
        rel = f"artifacts/g7_models/native/exports/{recipe}-{seed}-{row['split']}.npz"
        sig = evaluation["export_sha256"][rel]
        if a.sha(a.ROOT / rel) != sig:
            raise ValueError("Original prediction archive changed")
        with np.load(a.ROOT / rel, allow_pickle=False) as d:
            ids = d["sample_id"].tolist()
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate predictions")
            if row["id"] in ids:
                p = d["pressure"][ids.index(row["id"])]
                yield recipe, seed, gauged(p), "original_export", sig
                continue
        if row["id"] in evaluation["labels"][row["split"]]:
            raise ValueError(
                "Qualified original reference missing from its frozen prediction archive"
            )
        from g7_infer import pressure_from_geometry

        selection = a.read(a.ROOT / "reports/g7_models/native/selection.json")
        (m,) = [
            m
            for m in selection["members"]
            if m["recipe"] == recipe and m["seed"] == seed
        ]
        pred = pressure_from_geometry(
            np.load(path, allow_pickle=False), selection, recipe, [seed], "cpu"
        )
        yield (
            recipe,
            seed,
            gauged(pred["pressure"]),
            "frozen_weight_cpu_original_mac_unavailable",
            m["weights_sha256"],
        )


def field_metrics(prediction, target, mask, fit):
    truth = float(np.sqrt(np.mean(target.pressure[FIX.core][mask[FIX.core]] ** 2)))
    with np.errstate(invalid="ignore", divide="ignore"):
        result = score(prediction, target, mask)
    if not truth:
        result["core_relative_l2"] = np.nan
    result.update(
        core_true_rms=truth,
        core_pixels=int(mask[FIX.core].sum()),
        core_rel_floored=result["core_rmse"] / max(truth, fit.rms_floor),
        core_clamped=truth < fit.rms_floor,
        drop_clamped=target.drop < fit.drop_floor,
        drop_rel_floored=result["absolute_drop"] / max(target.drop, fit.drop_floor),
        R_clamped=target.resistance < fit.resistance_floor,
        R_rel_floored=result["absolute_R"]
        / max(target.resistance, fit.resistance_floor),
    )
    if not all(
        np.isfinite(v)
        for k, v in result.items()
        if isinstance(v, (float, np.floating))
        and not (k == "core_relative_l2" and not truth)
    ):
        raise ValueError("Nonfinite qualified metric")
    return result


def discrepancy(left, right):
    mask = left.active & right.active
    rmse, ratio = rms_metrics(left.pressure, right.pressure, mask)
    return {
        "common_core_pixels": int(mask[FIX.core].sum()),
        "common_core_rmse": rmse,
        "common_core_relative_l2": ratio,
        "signed_drop_change": left.drop - right.drop,
        "signed_R_change": left.resistance - right.resistance,
        "R_relative_change": (left.resistance - right.resistance) / right.resistance,
        "coarse_or_MAC_Q_actual": left.q,
        "fine_or_TRT_Q_actual": right.q,
    }


def aggregate(members, prefixes):
    if not members:
        return [], [], []
    df = pd.DataFrame(members)
    cases, seeds, summaries = [], [], []
    keys = [
        "split",
        "id",
        "role_rank",
        "group_id",
        "comparison",
        "reference",
        "support",
    ]
    for key, block in df.groupby(keys, sort=True):
        identity = dict(zip(keys, key))
        means = block.groupby("recipe")[list(METRICS)].mean()
        lookup = block.set_index(["recipe", "seed"])[list(METRICS)].to_dict("index")
        for lo, hi in (
            ("fill_mixed", "fill_drop"),
            ("sdf_drop", "fill_drop"),
            ("fill_mixed", "linear_pressure"),
            ("fill_mixed", "pod_pressure"),
        ):
            for metric in METRICS:
                cases.append(
                    {
                        **identity,
                        "contrast": lo + "-minus-" + hi,
                        "metric": metric,
                        "delta": means.at[lo, metric] - means.at[hi, metric],
                    }
                )
                for seed in SEEDS:
                    left = lookup[lo, seed][metric]
                    right = lookup[hi, seed if hi in RECIPES else 0][metric]

                    seeds.append(
                        {
                            **identity,
                            "contrast": lo + "-minus-" + hi,
                            "metric": metric,
                            "seed": seed,
                            "delta": left - right,
                        }
                    )

    def add_reference_shift(records, key_seed):
        frame = pd.DataFrame(records)
        idx = [
            "split",
            "id",
            "role_rank",
            "group_id",
            "comparison",
            "contrast",
            "metric",
        ] + key_seed
        paired = frame[
            (frame.support == "common") & frame.comparison.str.startswith("MAC")
        ]
        for key, group in paired.groupby(idx):
            if len(group) != 2:
                raise ValueError("Unpaired common-support contrasts")
            mac, trt = sorted(group.itertuples(), key=lambda r: r.reference)
            if not mac.reference.startswith("MAC") or not trt.reference.startswith(
                "TRT"
            ):
                raise ValueError("Unknown reference pair")
            records.append(
                {
                    **dict(zip(idx, key)),
                    "reference": "TRT_change_from_MAC",
                    "support": "common",
                    "delta": trt.delta - mac.delta,
                }
            )

    add_reference_shift(cases, [])
    add_reference_shift(seeds, ["seed"])
    for n in prefixes:
        eligible = pd.DataFrame([r for r in cases if r["role_rank"] <= n])
        if eligible.empty:
            continue
        labels = ["split", "comparison", "reference", "support", "contrast", "metric"]
        for group, block in eligible.groupby(labels):
            by = block.groupby("group_id", sort=True).delta.mean().dropna().to_numpy()
            sig = {
                **dict(zip(labels, group)),
                "prefix_per_role": n,
                "contributing_groups": len(by),
                "mean_delta": by.mean() if len(by) else None,
                "low95": None,
                "high95": None,
            }
            if n >= 8 and len(by) >= 2:
                rng = np.random.default_rng(6101)
                draws = rng.choice(by, (5000, len(by)), replace=True).mean(1)
                sig["low95"], sig["high95"] = np.quantile(draws, [0.025, 0.975])
            summaries.append(sig)
    return cases, seeds, summaries


def run(prefix, destination):
    panel = a.manifest()
    gate = a.decision(panel)
    if gate["mode"] == "pending":
        raise ValueError(gate["reason"])
    mode = gate["mode"]
    caps = a.PREFIX[mode]
    caps.index(prefix)
    split = {r["id"]: r for r in a.read(a.SPLIT)["rows"]}
    evaluation_file = a.ROOT / "reports/g7_models/native/evaluation.json"
    evaluation = a.read(evaluation_file)
    if (
        a.sha(evaluation_file, True) != EVAL_HASH
        or evaluation["confirmation_sha256"]
        != a.sha(a.ROOT / "reports/g7_confirmation_lock.json", True)
        or evaluation["selection_sha256"]
        != a.sha(a.ROOT / "reports/g7_models/native/selection.json", True)
    ):
        raise ValueError("Prediction, selection or confirmation fingerprint changed")
    simple, shape, baseline = load_baselines()
    statuses, members, direct, orders = [], [], [], {}
    for n in [i for i in caps if i <= prefix]:
        path = a.order_path(mode, n)
        order = a.checked_order(path) if path.is_file() else None
        if order:
            orders[path.name] = a.sha(path, True)
        deferrals = sorted(a.ORDERS.glob("defer-" + path.stem + "-*.json"))
        defer = a.read(deferrals[-1]) if deferrals else {}
        if defer and defer["gate"] != gate:
            raise ValueError("Deferred stages from different control evidence")
        slots = a.stages(panel, mode, n, gate["pair"])
        for ident, pairs in itertools.groupby(
            slots.items(), key=lambda pair: pair[1]["id"]
        ):
            row = split[ident]
            trts = {}
            identity = {"split": row["split"], "id": ident, "group_id": row["group_id"]}
            decisions = []
            for k, entry in pairs:
                h = entry["H"]
                identity["role_rank"] = entry["role_rank"]
                past = sorted((a.REF / a.SCOPE[mode] / k).glob("attempt-*"))
                rec = {
                    "H": h,
                    "status": "unreserved" if not order else "reserved_unstarted",
                }
                if k in defer.get("stages", []):
                    rec["status"] = "resource_deferred"
                    rec["deferral_sha256_lf"] = a.sha(deferrals[-1], True)
                if past:
                    if not order:
                        raise ValueError("Secondary job outside of sealed order")
                    if (past[-1] / "result.json").is_file():
                        rec["status"], target = trt(past[-1], row, h, mode)
                        meter = a.read(past[-1] / "result.json")
                        cause = (
                            a.read(past[-1] / "worker.json")
                            if (past[-1] / "worker.json").is_file()
                            else {}
                        )
                        rec.update(
                            result_sha256=a.sha(past[-1] / "result.json"),
                            folder=past[-1].relative_to(a.ROOT).as_posix(),
                            process_wall_s=meter["process_wall_s"],
                            exit_code=meter["exit_code"],
                            worker_status=cause.get("status"),
                            kinetic_status=cause.get("kinetic_status"),
                        )
                        if target:
                            trts[h] = target
                    else:
                        rec["status"] = "in_progress"
                decisions.append(rec)
            eligible = len(trts) == len(decisions)
            summary = {
                **identity,
                "mode": mode,
                "attempted": any(
                    r["status"]
                    not in {"unreserved", "reserved_unstarted", "resource_deferred"}
                    for r in decisions
                ),
                "all_physics_passed": eligible,
                "paired_with_primary_MAC": False,
                "stages": json.dumps(decisions),
                "eligible": eligible,
            }
            if eligible and mode == "feasibility":
                raw = [trts[h] for h in gate["pair"]]
                change = discrepancy(*raw)
                # Use the same conservative-restriction arrays, fine denominator and Boolean
                # gate as the five-control report, before model-scoring gauge normalization.
                formal = original.paired(
                    *[
                        (
                            t.pressure,
                            t.active,
                            {
                                "R": t.resistance,
                                "Q": t.q,
                                "drop": t.drop,
                                "status": "passed",
                            },
                        )
                        for t in raw
                    ]
                )
                eligible = formal["both_below_five_percent"]
                summary["eligible"] = eligible
                direct.append(
                    {
                        **identity,
                        "comparison": "adjacent_TRT_coarse_minus_fine",
                        "individual_mesh_pass": eligible,
                        "formal_common_core_relative_L2": formal[
                            "common_core_relative_L2"
                        ],
                        **change,
                    }
                )
            statuses.append(summary)
            if not eligible:
                continue
            pred = list(predictions(row, simple, shape, evaluation))
            for h, t in trts.items():
                t = replace(t, pressure=gauged(t.pressure, t.active))
                refs = []
                for mh in sorted({256, h}):
                    folder = folder_for(ident, mh // 128)
                    if (
                        not (folder / "result.json").is_file()
                        or a.read(folder / "result.json")["status"] != "passed"
                    ):
                        continue
                    if (
                        a.read(folder / "job.json")["factor"] != mh // 128
                        or a.read(folder / "job.json")["U"] != 1e-6
                    ):
                        raise ValueError("Unexpected MAC mesh/drive")
                    case = read_case(row, folder)
                    if mh == 256:
                        if evaluation["labels"][row["split"]][ident] != a.sha(
                            folder / "fields.npz"
                        ):
                            raise ValueError("Original MAC labels changed")
                        summary["paired_with_primary_MAC"] = True
                    p = gauged(case.pressure, case.active)
                    dp = FIX.drop(p)
                    m = Target(p, case.active, case.flux, dp, dp / case.flux)
                    refs.append(
                        (
                            f"MAC{mh}_TRT{h}",
                            [(f"MAC{mh}", m), (f"TRT{h}", t)],
                            m.active & t.active,
                        )
                    )
                    direct.append(
                        {
                            **identity,
                            "comparison": f"MAC{mh}_TRT{h}",
                            "same_grid": mh == h,
                            "MAC_result_sha256": a.sha(folder / "result.json"),
                            **discrepancy(m, t),
                        }
                    )
                if not refs:
                    refs.append((f"TRT{h}_only", [(f"TRT{h}", t)], None))
                for code, targets, common in refs:
                    for name, target in targets:
                        supports = {"own": target.active}
                        if common is not None:
                            supports["common"] = common
                        for typ, mask in supports.items():
                            for recipe, seed, field, source, dig in pred:
                                members.append(
                                    {
                                        **identity,
                                        "comparison": code,
                                        "reference": name,
                                        "support": typ,
                                        "recipe": recipe,
                                        "seed": seed,
                                        "prediction_source": source,
                                        "archive_or_weight_sha256": dig,
                                        **field_metrics(field, target, mask, simple),
                                    }
                                )
    case_table, seed_table, summary_table = aggregate(
        members, [n for n in caps if n <= prefix]
    )
    tables = {
        "enrollment": statuses,
        "predictions": members,
        "reference_changes": direct,
        "case_contrasts": case_table,
        "seed_contrasts": seed_table,
        "group_contrasts": summary_table,
    }
    stats = []
    for n in [v for v in caps if v <= prefix]:
        for role in panel["role_order"]:
            b = [r for r in statuses if r["split"] == role and r["role_rank"] <= n]
            stats.append(
                {
                    "prefix_per_role": n,
                    "split": role,
                    "assigned": len(b),
                    **{
                        k: sum(r[k] for r in b)
                        for k in (
                            "attempted",
                            "all_physics_passed",
                            "eligible",
                            "paired_with_primary_MAC",
                        )
                    },
                }
            )
    tables["coverage"] = stats
    if members:
        values = pd.DataFrame(seed_table)
        groups = [
            "split",
            "comparison",
            "reference",
            "support",
            "contrast",
            "metric",
            "seed",
        ]
        seed_means = []
        for n in [v for v in caps if v <= prefix]:
            effects = (
                values[values.role_rank <= n]
                .groupby(groups + ["group_id"])
                .delta.mean()
            )
            by_seed = (
                effects.groupby(groups)
                .agg(mean_delta="mean", contributing_groups="count")
                .reset_index()
            )
            by_seed["prefix_per_role"] = n
            by_seed["sign"] = np.sign(by_seed.mean_delta)
            seed_means.extend(by_seed.to_dict("records"))
        tables["seed_group_effects"] = seed_means
        df = pd.DataFrame(members)
        tables["floors_and_errors"] = (
            df.groupby(
                ["split", "comparison", "reference", "support", "recipe", "seed"]
            )
            .agg(
                **{k: (k, "mean") for k in METRICS},
                **{k + "_n": (k, "count") for k in METRICS},
                **{
                    k: (k, "sum") for k in ("core_clamped", "drop_clamped", "R_clamped")
                },
                cases=("id", "count"),
            )
            .reset_index()
            .to_dict("records")
        )
    if destination.exists():
        raise FileExistsError("Choose a fresh report directory for independent replay")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        out = Path(temp) / "scores"
        out.mkdir()
        for name, table in tables.items():
            pd.DataFrame(table).to_csv(out / (name + ".csv"), index=False)
        (out / "receipt.json").write_text(
            json.dumps(
                {
                    "mode": mode,
                    "gate": gate,
                    "prefix": prefix,
                    "orders": orders,
                    "scorer_sha256_lf": a.sha(Path(__file__), True),
                    "panel_sha256_lf": a.PANEL_HASH,
                    "evaluation_sha256_lf": EVAL_HASH,
                    "baselines": baseline,
                    "floors": {
                        k: getattr(simple, k)
                        for k in ("rms_floor", "drop_floor", "resistance_floor")
                    },
                    "units": "common numerical fixture pressure, volumetric flow per unit depth and pressure / flow",
                    "endpoints": "upstream minus downstream; Rtrue uses measured downstream flow, Rhat uses prescribed flow",
                    "scores_sha256": {p.name: a.sha(p) for p in out.glob("*.csv")},
                },
                indent=2,
            )
            + "\n",
            "utf8",
        )
        out.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.prefix, args.output.resolve())
