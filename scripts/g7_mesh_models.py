"""Compare frozen x2 predictions with paired x2 and x4 fields; isolate train-mesh sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from g6_study_analysis import cluster_interval
from g7_models import infer
from g7_native_data import ROOT, digest, document, read_case, selected_split
from g7_predict_baselines import fit_from, predictions, restore_fit
from g7_scoring import score
from g7_study_analysis import effects

KEYS = ("core_rmse", "core_rel", "full_rmse", "drop_abs", "drop_rel", "R_abs", "R_rel")
ARMS = ("fill_drop", "sdf_drop", "fill_mixed")


def membership(tag, seal):
    fit, shape, rec = restore_fit(tag)
    if set(rec["fit"]["training"]) != set(seal["train_ids"]):
        raise ValueError("Baseline training members do not match selection")
    return fit, shape


def native_members(population, indices, prediction_source, evaluations, role):
    if prediction_source != "cpu":
        for recipe in sorted(set(m["recipe"] for m in evaluations["members"])):
            for seed in (42, 43, 44):
                rel = f"artifacts/g7_models/native/exports/{recipe}-{seed}-{role}.npz"
                if digest(ROOT / rel) != prediction_source[rel]:
                    raise ValueError("Changed native prediction archive")
                with np.load(ROOT / rel, allow_pickle=False) as f:
                    mapping = {key: i for i, key in enumerate(f["sample_id"].tolist())}
                    fields = f["pressure"][[mapping[k] for k in indices]]
                    yield recipe, seed, fields
        return
    for member in evaluations["members"]:
        if member["recipe"] not in ARMS:
            continue
        ck = ROOT / member["checkpoint"]
        if digest(ck) != member["weights_sha256"]:
            raise ValueError("Changed development prediction weights")
        yield (
            member["recipe"],
            member["seed"],
            infer(ck, [c.solid for c in population], "cpu", batch=4),
        )


def one_row(c, p, model, seed, fit, grid):
    r = score(c, p, model, seed, fit)
    return dict(
        sample_id=r["sample_id"],
        group_id=r["group_id"],
        split=r["split"],
        model=model,
        seed=seed,
        target_factor=grid,
        **{k: r[k] for k in KEYS},
    )


def run(args):
    folder = ROOT / "reports/g7_models/native"
    selection_path = folder / "selection.json"
    seal = document(selection_path)
    split = selected_split(seal, "data/metadata/g7_split.json")
    registered = {r["sample_id"]: r for r in document(split)["rows"]}
    raw = document(args.refined)
    verification_src = [ROOT / "data/metadata/g7_split.json", split]
    if raw["split_sha256_lf"] not in {digest(s, text=True) for s in verification_src}:
        raise ValueError("Unexpected secondary reference enrollment")
    if args.stage == "dev":
        if any(r["split"] not in ("train", "dev") for r in raw["rows"]):
            raise ValueError(
                "Development decision only accepts a train/dev reference receipt"
            )
        src = "cpu"
    else:
        ev = document(folder / "evaluation.json")
        if ev["selection_sha256"] != digest(selection_path, text=True):
            raise ValueError("Evaluation refers to a different panel")
        src = ev["export_sha256"]
    fit, shape = membership(args.tag, seal)
    paths = {}
    incidence = []
    supported = {}
    for row in raw["rows"]:
        key = row["sample_id"]
        r = registered[key]
        levels = row["levels"]
        ok = all(levels[k]["status"] == "passed" for k in ("2", "4"))
        change = row["changes"].get("2_to_4", {})
        highest = max(map(int, levels))
        last_pair = row["changes"].get(f"{highest // 2}_to_{highest}", {})
        grid_supported = bool(
            ok
            and last_pair.get("both_pass_physics")
            and last_pair.get("below_five_percent")
        )
        if grid_supported:
            supported[key] = (highest, ROOT / levels[str(highest)]["folder"])
        incidence.append(
            dict(
                sample_id=key,
                group_id=r["group_id"],
                split=r["split"],
                status_2=levels["2"]["status"],
                status_4=levels["4"]["status"],
                eligible_both=ok,
                finest_attempt=highest,
                finest_pair_supported=grid_supported,
                R_change=change.get("R_relative_change"),
                core_pressure_change=change.get("common_core_relative_L2"),
                mesh_core_rmse=change.get("core_rmse"),
                mesh_drop_abs=(
                    abs(levels["4"]["drop"] - levels["2"]["drop"])
                    if all(levels[g].get("drop") is not None for g in ("2", "4"))
                    else None
                ),
                exceeds_5pct=(not change["below_five_percent"]) if change else None,
            )
        )
        if ok:
            paths.setdefault(r["split"], {})[key] = tuple(
                ROOT / levels[g]["folder"] for g in ("2", "4")
            )
    # Fit the geometry-only positive amplitude and rank-eight shape twice on identical common training IDs.
    train_pair = [
        [read_case(registered[k], folders[j]) for k, folders in paths["train"].items()]
        for j in (0, 1)
    ]
    controlled_fits = [fit_from(cases) for cases in train_pair]
    rows = []
    supported_rows = []
    for role, ids in paths.items():
        if args.stage == "dev" and role != "dev":
            continue
        baseline, refined = [
            [read_case(registered[k], v[i]) for k, v in ids.items()] for i in (0, 1)
        ]

        high_cases = {}
        if args.stage == "all":
            for c in refined:
                key = c.meta["sample_id"]
                if key in supported:
                    grid, path = supported[key]
                    high_cases[key] = (
                        grid,
                        c if grid == 4 else read_case(registered[key], path),
                    )

        def record(name, seed, fields):
            for left, right, pred in zip(baseline, refined, fields, strict=True):
                key = left.meta["sample_id"]
                if key in high_cases:
                    grid, truth = high_cases[key]
                    supported_rows.append(one_row(truth, pred, name, seed, fit, grid))
                rows.extend(
                    [
                        one_row(left, pred, name, seed, fit, 2),
                        one_row(right, pred, name, seed, fit, 4),
                    ]
                )

        for name, ps in predictions(fit, shape, baseline):
            record(name, 0, ps)
        for grid, (simple, pod) in zip((2, 4), controlled_fits, strict=True):
            for name, ps in predictions(simple, pod, baseline):
                if name in ("geometry_log_ridge_profile", "geometry_amplitude_pod"):
                    record(f"common_x{grid}_{name}", 0, ps)
        for name, seed, ps in native_members(baseline, list(ids), src, seal, role):
            record(name, seed, ps)
    df = pd.DataFrame(rows)
    enroll = pd.DataFrame(incidence)
    out = ROOT / "reports/g7_mesh_models" / args.stage
    out.mkdir(exist_ok=True, parents=True)
    enroll.to_csv(out / "eligibility.csv", index=False)
    df.to_parquet(out / "paired_fields.parquet", index=False)
    group = (
        df.groupby(["split", "model", "target_factor"])[list(KEYS)].mean().reset_index()
    )
    group.to_csv(out / "paired_means.csv", index=False)
    if supported_rows:
        qualified = pd.DataFrame(supported_rows)
        qualified.to_parquet(out / "finest_supported_fields.parquet", index=False)
        qualified.groupby(["split", "model"])[list(KEYS)].mean().to_csv(
            out / "finest_supported_means.csv"
        )
        effects(qualified[qualified.seed != 0]).to_csv(
            out / "finest_supported_effects.csv", index=False
        )
    paired_effects = []
    if args.stage == "all":
        for grid in (2, 4):
            e = effects(df[(df.seed != 0) & (df.target_factor == grid)]).assign(
                target_factor=grid
            )
            paired_effects.append(e)
        pd.concat(paired_effects).to_csv(out / "paired_effects.csv", index=False)
    associations = []
    target = (
        df[df.target_factor == 4]
        .groupby(["split", "model", "sample_id"])[["core_rmse", "drop_abs"]]
        .mean()
        .reset_index()
    )
    target = target.merge(
        enroll[["sample_id", "mesh_core_rmse", "mesh_drop_abs"]],
        on="sample_id",
        validate="many_to_one",
    )
    for (part, model), sub in target.groupby(["split", "model"]):
        for metric, mesh_metric in (
            ("core_rmse", "mesh_core_rmse"),
            ("drop_abs", "mesh_drop_abs"),
        ):
            a, b = sub[metric], sub[mesh_metric]
            ratio = a[b > 0] / b[b > 0]
            associations.append(
                dict(
                    split=part,
                    model=model,
                    metric=metric,
                    n=len(sub),
                    fraction_model_error_above_mesh_difference=float((a > b).mean()),
                    median_ratio_model_to_mesh=ratio.median(),
                    mean_model=a.mean(),
                    mean_mesh=b.mean(),
                )
            )
    pd.DataFrame(associations).to_csv(
        out / "model_vs_numerical_difference.csv", index=False
    )
    interactions = []
    for part, sub in df[df.model.isin(ARMS)].groupby("split"):
        for metric in ("core_rmse", "drop_abs", "core_rel", "drop_rel"):
            panel = sub.pivot(
                index=["sample_id", "group_id", "seed"],
                columns=["target_factor", "model"],
                values=metric,
            )
            for candidate in ARMS[1:]:
                coarse = panel[2, candidate] - panel[2, "fill_drop"]
                refined = panel[4, candidate] - panel[4, "fill_drop"]
                difference = (
                    (refined - coarse).groupby(level=["sample_id", "group_id"]).mean()
                )
                lo, hi = cluster_interval(
                    difference, difference.index.get_level_values("group_id")
                )
                interactions.append(
                    dict(
                        population=part,
                        candidate=candidate,
                        metric=metric,
                        paired=len(difference),
                        x2_effect=coarse.mean(),
                        x4_effect=refined.mean(),
                        change_of_effect=difference.mean(),
                        low95=lo,
                        high95=hi,
                        sign_reversal=bool(coarse.mean() * refined.mean() < 0),
                    )
                )
    pd.DataFrame(interactions).to_csv(
        out / "paired_effect_mesh_interaction.csv", index=False
    )
    shifts = []
    for (role, model), values in df.groupby(["split", "model"]):
        for m in KEYS:
            P = values.pivot(
                index=["sample_id", "group_id", "seed"],
                columns="target_factor",
                values=m,
            )
            d = (P[4] - P[2]).groupby(level=["sample_id", "group_id"]).mean()
            lo, hi = cluster_interval(d, d.index.get_level_values("group_id"))
            shifts.append(
                dict(
                    split=role,
                    model=model,
                    metric=m,
                    n=len(d),
                    coarse=P[2].mean(),
                    refined=P[4].mean(),
                    delta=d.mean(),
                    fraction=d.mean() / P[2].mean(),
                    delta_low95=lo,
                    delta_high95=hi,
                )
            )
    shift = pd.DataFrame(shifts)
    shift.to_csv(out / "mesh_error_shift.csv", index=False)
    if args.stage == "dev":
        both = enroll[enroll.eligible_both]
        incidence = float(both.exceeds_5pct.astype(bool).mean())
        subset = shift[
            shift.model.isin(ARMS) & shift.metric.isin(("drop_abs", "core_rmse"))
        ]
        guard = float(subset.fraction.abs().max())
        reversal = []
        for metric in ("drop_abs", "core_rmse"):
            pivot = group.pivot(index="model", columns="target_factor", values=metric)
            for candidate in ARMS[1:]:
                vals = (pivot.loc[candidate] - pivot.loc["fill_drop"]) / pivot.loc[
                    "fill_drop"
                ]
                if vals[2] * vals[4] < 0 and max(abs(vals)) >= 0.05:
                    reversal.append([candidate, metric, float(vals[2]), float(vals[4])])
        decision = dict(
            paired_train=len(paths["train"]),
            paired_dev=len(paths["dev"]),
            fraction_over_mesh_gate=incidence,
            max_neural_dev_absolute_error_fraction_shift=guard,
            qualifying_reversals=reversal,
            trigger=bool(incidence >= 0.20 and (guard >= 0.10 or reversal)),
            selection_sha256_lf=digest(selection_path, text=True),
            reference_sha256_lf=digest(args.refined, text=True),
            selection_sha256=digest(selection_path, text=True),
            x4_fit_receipt_sha256=digest(args.refined, text=True),
            x4_fit_receipt_path=args.refined.resolve().relative_to(ROOT).as_posix(),
            evidence="reports/g7_mesh_models/dev",
            decision_data="training and development only",
            test_opened=False,
        )
        (out / "decision.json").write_text(
            json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        stable_decision = folder / "reference_sensitivity_decision.json"
        if stable_decision.is_file() and document(stable_decision) != decision:
            raise ValueError(
                "A different native reference-sensitivity decision was already published"
            )
        stable_decision.write_text(
            json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        print(decision)
    (out / "reference_receipt.json").write_text(
        json.dumps(
            dict(
                source=args.refined.resolve().relative_to(ROOT).as_posix(),
                source_sha256_lf=digest(args.refined, text=True),
                primary_selection_sha256_lf=digest(selection_path, text=True),
                baseline_fit_sha256_lf=digest(
                    ROOT / "reports/g7_native_baselines" / args.tag / "fit.json",
                    text=True,
                ),
                stage=args.stage,
                paired_score_rows=len(df),
                numerically_supported_score_rows=len(supported_rows),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    print(args.stage, len(df), "paired model-case-target rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "all"])
    p.add_argument("--refined", type=Path, required=True)
    p.add_argument("--tag", choices=["initial", "expanded"], default="initial")
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run(p.parse_args())
