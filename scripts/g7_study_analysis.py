"""Evaluate sealed G7 fields and frozen geometric baselines with paired cluster-level uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from g6_study_analysis import cluster_interval
from g7_native_data import FIX, ROOT, digest, document, selected_split
from g7_predict_baselines import NAMES, fit_from, native_cases, predictions, restore_fit
from g7_scoring import score, summarized
from g7_risk_diagnostics import analyze as risk_alternatives
from g7_paired_skill import field_drop_association, matched_geometry, skill_intervals

CONTRASTS = (
    ("SDF at core plus drop", "fill_drop", "sdf_drop", "primary"),
    ("Amplitude balance at core plus drop", "fill_drop", "fill_mixed", "primary"),
    ("Core weighting vs full grid", "fill_full", "fill_core", "secondary"),
    ("Drop term at core-only loss", "fill_core", "fill_drop", "secondary"),
)
METRICS = (
    "core_rmse",
    "core_rel",
    "full_rmse",
    "drop_abs",
    "drop_rel",
    "R_abs",
    "R_rel",
)


def effects(df):
    out = []
    for population, rows in df.groupby("split"):
        for description, base, candidate, order in CONTRASTS:
            ss = rows[rows.model.isin((base, candidate))]
            for metric in METRICS:
                pair = ss.pivot(
                    index=["sample_id", "group_id", "seed"],
                    columns="model",
                    values=metric,
                )
                if pair.isna().any().any():
                    raise ValueError("Incomplete paired panel")
                d = (pair[candidate] - pair[base]).unstack("seed")
                if set(d.columns) != {42, 43, 44} or d.isna().any().any():
                    raise ValueError("Three matched seeds are required")
                per_case = d.mean(axis=1)
                groups = d.index.get_level_values("group_id")
                lo, hi = (
                    (np.nan, np.nan)
                    if population.startswith("real_dev")
                    else cluster_interval(per_case, groups)
                )
                values = d.mean(axis=0)
                out.append(
                    dict(
                        population=population,
                        comparison=description,
                        order=order,
                        metric=metric,
                        groups=groups.nunique(),
                        n=len(d),
                        baseline=pair[base].mean(),
                        candidate=pair[candidate].mean(),
                        delta=per_case.mean(),
                        percent_change=per_case.mean() / pair[base].mean() * 100,
                        low95=lo,
                        high95=hi,
                        all_seeds_lower=bool((values < 0).all()),
                        consistent_improvement=bool((values < 0).all() and hi < 0),
                        **{f"seed{s}_delta": values[s] for s in d.columns},
                    )
                )
    return pd.DataFrame(out)


def risk(ens):
    curves, misses = [], []
    for model, sub in ens.groupby("model"):
        dev = sub[sub.split == "dev"]
        for pop, g in sub.groupby("split"):
            if pop == "train":
                continue
            for metric, spread in (
                ("drop_abs", "drop_spread"),
                ("core_rmse", "core_spread"),
                ("drop_rel", "drop_spread"),
                ("core_rel", "core_spread"),
            ):
                limit = dev[metric].quantile(0.75)
                threshold = dev[spread].quantile(0.75)
                high = g[metric] > limit
                flag = g[spread] > threshold
                missed = g[high & ~flag].sort_values(
                    [metric, "sample_id"], ascending=[False, True]
                )
                misses.append(
                    dict(
                        model=model,
                        population=pop,
                        metric=metric,
                        n=len(g),
                        dev_error_q75=limit,
                        dev_spread_q75=threshold,
                        high=int(high.sum()),
                        flagged=int(flag.sum()),
                        caught=int((high & flag).sum()),
                        missed=len(missed),
                        false_positive=int((~high & flag).sum()),
                        miss_rate=len(missed) / high.sum() if high.any() else np.nan,
                        worst_missed=missed.iloc[0].sample_id
                        if not missed.empty
                        else None,
                    )
                )
                for ranker in (spread, "geometry_distance", metric):
                    ordered = g.sort_values([ranker, "sample_id"])
                    rho = (
                        spearmanr(g[ranker], g[metric]).statistic
                        if min(g[ranker].nunique(), g[metric].nunique()) > 1
                        else np.nan
                    )
                    for cov in (1, 0.75, 0.5, 0.25):
                        keep = max(1, int(np.ceil(cov * len(g))))
                        curves.append(
                            dict(
                                model=model,
                                population=pop,
                                metric=metric,
                                rank=ranker,
                                requested=cov,
                                coverage=keep / len(g),
                                retained=keep,
                                mean_error=ordered[metric].iloc[:keep].mean(),
                                spearman=rho,
                            )
                        )
    return pd.DataFrame(curves), pd.DataFrame(misses)


def run(domain, tag):
    reports = ROOT / "reports/g7_models" / domain
    record = document(reports / "evaluation.json")
    sealpath = reports / "selection.json"
    seal = document(sealpath)
    if (
        record["selection_sha256"] != digest(sealpath, text=True)
        or seal["heldout_labels_opened"] != 0
    ):
        raise ValueError("Missing or changed fitting seal")
    fallback = "data/metadata/" + (
        "g6_split.json" if domain == "g6_diagnostic" else "g7_split.json"
    )
    split = selected_split(seal, fallback)
    by_role = {}
    if domain == "g6_diagnostic":
        from g7_historical_models import FIX as fix, read_case as old_case

        for row in document(split)["rows"]:
            by_role.setdefault(row["split"], []).append(old_case(row))
        fit, shape = fit_from(by_role["train"], fix, group_equal=False)
    else:
        fix = FIX
        for role in record["labels"]:
            by_role[role], failed = native_cases({role}, split)
            if {r["sample_id"] for r in failed} != {
                r["sample_id"] for r in record["failed"][role]
            }:
                raise ValueError("Terminal exclusion mismatch")
        fit, shape, baseline = restore_fit(tag)
        if baseline["fit"]["training"] != record["labels"]["train"]:
            raise ValueError("Frozen baseline and neural training memberships differ")
    for role, cs in by_role.items():
        if {c.meta["sample_id"] for c in cs} != set(record["labels"][role]):
            raise ValueError("Evaluation sample mismatch")
        for c in cs:
            directory = "g6_reference" if domain == "g6_diagnostic" else "g7_reference"
            res = document(
                ROOT
                / "artifacts"
                / directory
                / "labels"
                / c.meta["sample_id"]
                / "result.json"
            )
            if res["fields_sha256"] != record["labels"][role][c.meta["sample_id"]]:
                raise ValueError("Evaluation reference hash mismatch")
    from g7_scoring import descriptors

    train_x = np.stack([descriptors(c, fix) for c in by_role["train"]])
    std = train_x.std(0)
    std = np.where(std > 1e-12, std, 1)
    out = ROOT / "reports/g7_results" / domain
    out.mkdir(exist_ok=True, parents=True)
    members = []
    ensembles = []
    hashes = record["export_sha256"]
    for role, cs in by_role.items():
        ids = [c.meta["sample_id"] for c in cs]
        keys = {k: i for i, k in enumerate(ids)}
        distance = {
            c.meta["sample_id"]: float(
                np.linalg.norm((train_x - descriptors(c, fix)) / std, axis=1).min()
            )
            for c in cs
        }
        for name, fields in predictions(fit, shape, cs):
            members.extend(
                score(c, p, name, 0, fit) for c, p in zip(cs, fields, strict=True)
            )
        for recipe in sorted({m["recipe"] for m in seal["members"]}):
            fields = []
            for seed in (42, 43, 44):
                name = (
                    f"artifacts/g7_models/{domain}/exports/{recipe}-{seed}-{role}.npz"
                )
                if digest(ROOT / name) != hashes[name]:
                    raise ValueError("Changed predictions")
                with np.load(ROOT / name, allow_pickle=False) as file:
                    given = file["sample_id"].tolist()
                    if len(given) != len(ids) or set(given) != set(ids):
                        raise ValueError("Missing predictions")
                    ordered = np.argsort([keys[s] for s in given])
                    predictions_i = file["pressure"][ordered]
                fields.append(predictions_i)
                members.extend(
                    score(c, p, recipe, seed, fit)
                    for c, p in zip(cs, predictions_i, strict=True)
                )
            avg = np.mean(fields, axis=0, dtype="f8")
            for i, c in enumerate(cs):
                per = np.stack([p[i] for p in fields]).astype("f8")
                s = score(c, avg[i], recipe, -1, fit)
                s.update(
                    drop_spread=np.std([fix.drop(p) for p in per], ddof=1),
                    core_spread=per[:, fix.core][:, c.active[fix.core]]
                    .std(axis=0, ddof=1)
                    .mean(),
                    geometry_distance=distance[c.meta["sample_id"]],
                )
                ensembles.append(s)
    df = pd.DataFrame(members)
    ens = pd.DataFrame(ensembles)
    df.to_parquet(out / "members.parquet", index=False)
    ens.to_parquet(out / "ensembles.parquet", index=False)
    detail = pd.concat([df, ens], ignore_index=True)
    detail.groupby(["split", "model", "seed"]).agg(
        n=("sample_id", "size"),
        groups=("group_id", "nunique"),
        full_rmse=("full_rmse", "mean"),
        full_rel=("full_rel", "mean"),
        full_rel_p90=("full_rel", lambda x: x.quantile(0.9)),
        core_absolute_p90=("core_rmse", lambda x: x.quantile(0.9)),
        core_rel_floored=("core_rel_floored", "mean"),
        core_floor_used=("core_clamped", "sum"),
        drop_floor_used=("drop_clamped", "sum"),
        median_Q=("q_actual", "median"),
        min_Q=("q_actual", "min"),
        max_Q=("q_actual", "max"),
        mean_R=("R_true", "mean"),
        mean_predicted_R=("R_pred", "mean"),
        R_relative_p90=("R_rel", lambda x: x.quantile(0.9)),
    ).to_csv(out / "field_and_flow_summary.csv")
    sums = summarized(df)
    sums.to_csv(out / "skill_by_member_and_bin.csv", index=False)
    agg = (
        sums[sums.binning == "all"]
        .drop(columns=["seed", "binning", "bin_value"])
        .groupby(["split", "model"])
        .mean()
        .reset_index()
    )
    agg.to_csv(out / "absolute_and_relative.csv", index=False)
    paired = effects(df)
    paired.to_csv(out / "paired_effects.csv", index=False)
    skill_intervals(df, ens).to_csv(out / "paired_baseline_skill.csv", index=False)
    field_drop_association(ens).to_csv(out / "field_drop_association.csv", index=False)
    ensemble_summary = summarized(pd.concat([ens, df[df.seed == 0]], ignore_index=True))
    ensemble_summary[ensemble_summary.seed == -1].to_csv(
        out / "ensemble_by_bin.csv", index=False
    )
    if domain == "native":
        pairs, family_stats = matched_geometry(ens, document(split)["rows"])
        pairs.to_csv(out / "matched_geometry_cases.csv", index=False)
        family_stats.to_csv(out / "matched_geometry_effects.csv", index=False)
    coverage, misses = risk(ens)
    coverage.to_csv(out / "risk_coverage.csv", index=False)
    misses.to_csv(out / "missed_errors.csv", index=False)
    events, alternatives = risk_alternatives(ens, fit.drop_floor)
    events.to_csv(out / "alternative_risk_events.csv", index=False)
    alternatives.to_csv(out / "alternative_risk_coverage.csv", index=False)
    keep = df[df.core_rmse.notna()]
    np.testing.assert_allclose(
        keep.core_rmse**2,
        keep.amplitude_component_mse
        + keep.shape_component_mse
        + keep.amplitude_shape_cross_mse,
        rtol=1e-8,
        atol=1e-20,
    )
    reconciled = keep.groupby(["split", "model", "seed"])[
        ["amplitude_component_mse", "shape_component_mse", "amplitude_shape_cross_mse"]
    ].mean()
    reconciled.to_csv(out / "amplitude_and_shape_mse.csv")
    print(
        domain, len(df), len(ens), "rows;", len(paired), "paired contrasts", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["native", "g6_diagnostic"])
    p.add_argument("--tag", choices=["initial", "expanded"], default="initial")
    a = p.parse_args()
    with threadpool_limits(2):
        run(a.domain, a.tag)
