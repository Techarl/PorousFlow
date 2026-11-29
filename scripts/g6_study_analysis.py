"""Paired geometry-level tests, engineering risk rankings, and selected failure fields."""

import json

import matplotlib
import numpy as np
import pandas as pd
from g6_models import CFG, DOWN, LABELS, REPORT, ROOT, SPLIT, UP, A, B
from g6_models_evaluate import metric_row
from g6_result_data import population, prediction, reference, verified_inputs
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

matplotlib.use("Agg")
from matplotlib import pyplot as plt

OUT = ROOT / "reports/g6_study"
DESCRIPTORS = ["porosity", "through_pore_fraction", "widest_path_clearance_px"]
COMPARISONS = [
    ("SDF at base loss", "fno_fill_base", "fno_sdf_base"),
    ("SDF at engineering loss", "fno_fill_engineering", "fno_sdf_engineering"),
    ("Engineering loss at fill", "fno_fill_base", "fno_fill_engineering"),
    ("Engineering loss at SDF", "fno_sdf_base", "fno_sdf_engineering"),
]


def cluster_interval(diff, groups, n_draws=5000):
    grouped = (
        pd.DataFrame({"d": diff, "g": groups}).groupby("g")["d"].agg(["sum", "size"])
    )
    if len(grouped) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(6101)
    idx = rng.integers(len(grouped), size=(n_draws, len(grouped)))
    draws = grouped["sum"].to_numpy()[idx].sum(1) / grouped["size"].to_numpy()[idx].sum(
        1
    )
    return np.quantile(draws, [0.025, 0.975])


def paired(table):
    rows = []
    for part, sub in table.groupby("population"):
        parent_data = sub["material_parent"].notna().any()
        for name, base, candidate in COMPARISONS:
            for metric in ["core_rmse", "drop_abs_error"]:
                wide = sub[sub.model.isin([base, candidate])].pivot(
                    index=["sample_id", "group_id", "seed"],
                    columns="model",
                    values=metric,
                )
                if wide.isna().any().any() or set(wide.columns) != {base, candidate}:
                    raise ValueError("Incomplete paired model comparison")
                groups = (wide[candidate] - wide[base]).unstack("seed")
                if (
                    set(groups.columns) != set(CFG["seeds"])
                    or groups.isna().any().any()
                ):
                    raise ValueError("Seed or geometry mismatch")
                d = groups.mean(axis=1)
                ci = (
                    (np.nan, np.nan)
                    if parent_data
                    else cluster_interval(d, d.index.get_level_values("group_id"))
                )
                rows.append(
                    {
                        "population": part,
                        "contrast": name,
                        "metric": metric,
                        "baseline": float(wide[base].mean()),
                        "candidate": float(wide[candidate].mean()),
                        "delta": float(d.mean()),
                        "relative_delta_pct": 100 * float(d.mean() / wide[base].mean()),
                        "ci_low": ci[0],
                        "ci_high": ci[1],
                        "n_geometry": len(d),
                        "n_groups": d.index.get_level_values("group_id").nunique(),
                        **{
                            f"seed_{s}_delta": float(groups[s].mean())
                            for s in groups.columns
                        },
                        "consistent_improvement": bool(
                            all(groups.mean(axis=0) < 0) and ci[1] < 0
                        ),
                    }
                )
    return pd.DataFrame(rows)


def summarize(table):
    grouped = table.groupby(["population", "model", "seed"], sort=True)
    s = grouped.agg(
        n_geometry=("sample_id", "size"),
        n_groups=("group_id", "nunique"),
        core_rmse=("core_rmse", "mean"),
        core_relative_l2=("core_relative_l2", "mean"),
        full_rmse=("full_rmse", "mean"),
        near_wall_rmse=("near_wall_rmse", "mean"),
        buffer_rmse=("buffer_rmse", "mean"),
        drop_mae=("drop_abs_error", "mean"),
        drop_bias=("drop_error", "mean"),
        p90_abs_drop=("drop_abs_error", lambda a: a.quantile(0.9)),
        drop_relative_mae=("drop_relative_abs", "mean"),
        valid_relative=("drop_relative_abs", "count"),
    ).reset_index()
    return s, s.drop(columns="seed").groupby(
        ["population", "model"]
    ).mean().reset_index()


def full_field_readouts(record, table):
    """Use the familiar full-grid errors on this benchmark's native linear pressure."""
    rows = []
    for (arm, seed), subset in table.groupby(["model", "seed"]):
        if arm == "scalar":
            continue
        keys, fields = prediction(record["export_sha256"], arm, seed)
        lookup = subset.set_index("sample_id")
        for key, field in zip(keys, fields, strict=True):
            target, _, _ = reference(record, key)
            error = np.asarray(field, dtype=float) - target
            norm = np.linalg.norm(target)
            rmse = np.sqrt(np.mean(error**2))
            np.testing.assert_allclose(
                rmse, lookup.loc[key, "full_rmse"], rtol=2e-6, atol=1e-12
            )
            rows.append(
                {
                    "model": arm,
                    "seed": seed,
                    "sample_id": key,
                    "population": lookup.loc[key, "population"],
                    "full_rmse": rmse,
                    "full_mae": np.mean(abs(error)),
                    "full_relative_l2": np.linalg.norm(error) / norm
                    if norm
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def ensemble(record, meta):
    contract = json.loads((REPORT / "train_contract.json").read_bytes())
    training = [
        r
        for r in meta.values()
        if r["split"] == "train"
        and json.loads((LABELS / r["sample_id"] / "result.json").read_bytes())["status"]
        == "passed"
    ]
    desc = np.array([[r[k] for k in DESCRIPTORS] for r in training])
    scale = desc.std(0)
    const = scale < 1.0e-12
    denom = np.where(const, 1, scale)
    rows, base_fields = [], {}
    for arm in (
        "fno_fill_base",
        "fno_sdf_base",
        "fno_fill_engineering",
        "fno_sdf_engineering",
        "cnn",
    ):
        members = [prediction(record["export_sha256"], arm, s) for s in CFG["seeds"]]
        ids = members[0][0]
        if any(member[0] != ids for member in members):
            raise ValueError("Prediction ids differ")
        for i, key in enumerate(ids):
            r = meta[key]
            p, active, solid = reference(record, key)
            field = np.stack([v[i] for _, v in members]).astype("f8")
            mean = field.mean(0)
            spread = field.std(0, ddof=1)
            dr = field[:, UP].mean((1, 2)) - field[:, DOWN].mean((1, 2))
            d = np.array([r[k] for k in DESCRIPTORS])
            dist = cdist((d / denom)[None, ~const], (desc / denom)[:, ~const]).min()
            m = metric_row(r, mean, p, active, solid, contract)
            rows.append(
                {
                    **m,
                    "model": arm,
                    "population": population(r),
                    "spread_drop": dr.std(ddof=1),
                    "spread_core": float(spread[A:B][active[A:B]].mean()),
                    "geometry_distance": dist,
                    "range_fraction": m["below_train_min_fraction"]
                    + m["above_train_max_fraction"],
                }
            )
            if arm == "fno_fill_base":
                base_fields[key] = mean
    return pd.DataFrame(rows), base_fields


def effect_figure(result):
    splits = {
        "test_id": "Known family",
        "test_family": "Held-out Voronoi",
        "test_porosity": "Higher porosity",
    }
    fig, panels = plt.subplots(
        2, 3, figsize=(13.5, 6.5), constrained_layout=True, sharey=True
    )
    for j, (split, title) in enumerate(splits.items()):
        for i, metric in enumerate(("core_rmse", "drop_abs_error")):
            panel = panels[i, j]
            data = result[
                (result.population == split) & (result.metric == metric)
            ].set_index("contrast")
            for y, (name, _, _) in enumerate(COMPARISONS):
                if name not in data.index:
                    continue
                row = data.loc[name]
                scale = 100 / row.baseline
                color = "#007966" if row.delta < 0 else "#a24528"
                panel.hlines(
                    y, scale * row.ci_low, scale * row.ci_high, lw=3, color=color
                )
                for seed in CFG["seeds"]:
                    panel.plot(
                        scale * row[f"seed_{seed}_delta"],
                        y + 0.19,
                        marker="|",
                        color="#505d67",
                        ms=6,
                    )
                panel.plot(scale * row.delta, y, marker="o", color=color, ms=6)
            panel.axvline(0, color="#5e6063", linestyle="--", lw=0.9)
            panel.set_yticks(
                range(len(COMPARISONS)),
                [
                    "SDF / baseline loss",
                    "SDF / engineering loss",
                    "Engineering loss / fill",
                    "Engineering loss / SDF",
                ],
            )
            panel.set_title(
                title + (" · core pressure RMSE" if i == 0 else " · drop MAE")
            )
            panel.set_ylim(3.6, -0.7)
            panel.set_xlabel("Change from paired control (%)")
            panel.grid(axis="x", alpha=0.2)
    fig.suptitle("Paired model changes on unseen geometries")
    fig.savefig(OUT / "paired_effects.png", dpi=155)
    plt.close(fig)


def matched_family_shift(ensembles):
    """Use the frozen pairs intact, including identities of missing partners."""
    pairs = json.loads(SPLIT.read_bytes())["pairs"]
    rows, summary = [], []
    for arm, sub in ensembles.groupby("model"):
        indexed = sub.set_index("sample_id")
        cases = []
        for pair in pairs:
            a, b = pair["id"], pair["family"]
            rec = {
                "model": arm,
                "id_control": a,
                "family_holdout": b,
                "control_ok": a in indexed.index,
                "family_ok": b in indexed.index,
                "porosity_difference": pair["phi_family"] - pair["phi_id"],
            }
            if rec["control_ok"] and rec["family_ok"]:
                for metric in (
                    "core_rmse",
                    "drop_abs_error",
                    "core_relative_l2",
                    "drop_true",
                ):
                    rec[metric + "_control"] = indexed.loc[a, metric]
                    rec[metric + "_family"] = indexed.loc[b, metric]
                    rec[metric + "_delta"] = (
                        rec[metric + "_family"] - rec[metric + "_control"]
                    )
                cases.append(rec)
            rows.append(rec)
        for metric in ("core_rmse", "drop_abs_error", "core_relative_l2", "drop_true"):
            ds = pd.DataFrame(cases)
            if ds.empty:
                continue
            delta = ds[metric + "_delta"]
            low, high = cluster_interval(delta, ds.id_control)
            summary.append(
                {
                    "model": arm,
                    "metric": metric,
                    "attempted_pairs": len(pairs),
                    "valid_pairs": len(cases),
                    "control": ds[metric + "_control"].mean(),
                    "family": ds[metric + "_family"].mean(),
                    "delta": delta.mean(),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(summary)


def risk_table(ensembles):
    records = []
    for (part, arm), sub in ensembles.groupby(["population", "model"]):
        for metric, signal in (
            ("core_rmse", "spread_core"),
            ("drop_abs_error", "spread_drop"),
        ):
            for ranker in (signal, "geometry_distance", "range_fraction", metric):
                a = sub.sort_values([ranker, "sample_id"])
                rho = (
                    spearmanr(a[ranker], a[metric]).statistic
                    if min(a[ranker].nunique(), a[metric].nunique()) > 1
                    else np.nan
                )
                for cover in (1, 0.75, 0.5, 0.25):
                    keep = max(1, int(np.ceil(len(a) * cover)))
                    records.append(
                        {
                            "population": part,
                            "model": arm,
                            "metric": metric,
                            "ranking": ranker,
                            "oracle_ranking": ranker == metric,
                            "coverage_requested": cover,
                            "coverage_actual": keep / len(a),
                            "n_retained": keep,
                            "mean_retained_error": a[metric].iloc[:keep].mean(),
                            "spearman": rho,
                        }
                    )
    return pd.DataFrame(records)


def geometry_associations(ensemble_rows, metadata):
    # Descriptive associations on already-sealed outputs, conditional on population.
    rows = []
    for (pop, arm), sub in ensemble_rows.groupby(["population", "model"]):
        for key in DESCRIPTORS:
            x = pd.Series([metadata[i][key] for i in sub.sample_id])
            for metric in ("core_rmse", "drop_abs_error", "drop_error", "drop_true"):
                y = sub[metric]
                rho = (
                    spearmanr(x, y).statistic
                    if min(x.nunique(), y.nunique()) > 1
                    else np.nan
                )
                rows.append(
                    {
                        "population": pop,
                        "model": arm,
                        "n_geometry": len(sub),
                        "geometry_variable": key,
                        "outcome": metric,
                        "spearman": rho,
                    }
                )
    return pd.DataFrame(rows)


def field_drop_and_misses(ensembles):
    associations, decisions = [], []
    for arm, members in ensembles.groupby("model"):
        development = members[members.population == "dev"]
        if development.empty:
            raise ValueError("Development cases required for descriptive cutoffs")
        for pop, group in members.groupby("population"):
            for field, drop in (
                ("core_rmse", "drop_abs_error"),
                ("core_relative_l2", "drop_relative_abs"),
            ):
                values = group[[field, drop]].dropna()
                rho = (
                    spearmanr(values[field], values[drop]).statistic
                    if min(values.nunique()) > 1
                    else np.nan
                )
                associations.append(
                    {
                        "model": arm,
                        "population": pop,
                        "field": field,
                        "drop": drop,
                        "n": len(values),
                        "spearman": rho,
                    }
                )
            for outcome, spread in (
                ("core_rmse", "spread_core"),
                ("drop_abs_error", "spread_drop"),
            ):
                error_limit = development[outcome].quantile(0.75)
                high = group[outcome] > error_limit
                for signal in (spread, "geometry_distance", "range_fraction"):
                    signal_limit = development[signal].quantile(0.75)
                    flag = group[signal] > signal_limit
                    missed = group.loc[high & ~flag].sort_values(
                        [outcome, "sample_id"], ascending=[False, True]
                    )
                    decisions.append(
                        {
                            "model": arm,
                            "population": pop,
                            "outcome": outcome,
                            "signal": signal,
                            "n": len(group),
                            "dev_outcome_q75": error_limit,
                            "dev_signal_q75": signal_limit,
                            "actual_high": int(high.sum()),
                            "flagged": int(flag.sum()),
                            "caught": int((flag & high).sum()),
                            "missed": len(missed),
                            "false_alarm": int((flag & ~high).sum()),
                            "worst_missed_id": missed.sample_id.iloc[0]
                            if len(missed)
                            else None,
                            "worst_missed_error": missed[outcome].iloc[0]
                            if len(missed)
                            else np.nan,
                        }
                    )
    return pd.DataFrame(associations), pd.DataFrame(decisions)


def cases(ens, base_fields, record):
    records = []
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    for part, sub in ens[ens.model.eq("fno_fill_base")].groupby("population"):
        if part == "dev":
            continue
        selected = {}
        for metric in ("drop_abs_error", "core_rmse"):
            r = sub.sort_values([metric, "sample_id"], ascending=[False, True]).iloc[0]
            selected.setdefault(r.sample_id, []).append(metric)
        for key, why in selected.items():
            obs, active, solid = reference(record, key)
            pred = base_fields[key]
            row = sub[sub.sample_id == key].iloc[0]
            fig, axes = plt.subplots(1, 4, figsize=(12, 3.25), constrained_layout=True)
            axes[0].imshow(solid.T, origin="lower", cmap="gray_r", vmin=0, vmax=1)
            fields = [np.ma.array(t.T, mask=~active.T) for t in (obs, pred, pred - obs)]
            lo, hi = min(v.min() for v in fields[:2]), max(v.max() for v in fields[:2])
            limit = max(abs(fields[2]).max(), 1e-14)
            for ax, field, limits, cm in zip(
                axes[1:],
                fields,
                [(lo, hi), (lo, hi), (-limit, limit)],
                ["viridis", "viridis", "RdBu_r"],
            ):
                cmap = plt.get_cmap(cm).copy()
                cmap.set_bad("#d8d8d8")
                im = ax.imshow(
                    field, origin="lower", vmin=limits[0], vmax=limits[1], cmap=cmap
                )
                fig.colorbar(im, ax=ax, shrink=0.73, orientation="horizontal")
            for ax, label in zip(
                axes,
                [
                    "Solid mask",
                    "Reference pressure",
                    "Predicted pressure",
                    "Predicted − reference",
                ],
            ):
                ax.set_title(label)
                ax.set_xlabel("x (cell)")
                for slab in (UP, DOWN):
                    ax.axvspan(
                        slab.start - 0.5,
                        slab.stop - 0.5,
                        fc="none",
                        ec="#e89a41",
                        lw=0.8,
                    )
            axes[0].set_ylabel("y (cell)")
            fig.suptitle(f"{part}   {key}   |   " + ", ".join(why))
            dest = figdir / (key + ".png")
            fig.savefig(dest, dpi=145)
            plt.close(fig)
            records.append(
                {
                    "population": part,
                    "sample_id": key,
                    "selection": "+".join(why),
                    "drop_true": row.drop_true,
                    "drop_pred": row.drop_pred,
                    "core_rmse": row.core_rmse,
                    "figure": dest.relative_to(ROOT).as_posix(),
                }
            )
    return pd.DataFrame(records)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    record, meta, table = verified_inputs()
    full_field_readouts(record, table).to_parquet(
        OUT / "full_field.parquet", index=False
    )
    a, b = summarize(table)
    a.to_csv(OUT / "per_seed.csv", index=False)
    b.to_csv(OUT / "model_summary.csv", index=False)
    contrasts = paired(table)
    contrasts.to_csv(OUT / "paired_effects.csv", index=False)
    effect_figure(contrasts)
    ens, base = ensemble(record, meta)
    ens.to_parquet(OUT / "ensembles.parquet", index=False)
    matched, shifts = matched_family_shift(ens)
    matched.to_csv(OUT / "matched_pairs.csv", index=False)
    shifts.to_csv(OUT / "matched_family_shift.csv", index=False)
    geometry_associations(ens, meta).to_csv(
        OUT / "geometry_associations.csv", index=False
    )
    risk_table(ens).to_csv(OUT / "risk_coverage.csv", index=False)
    associations, misses = field_drop_and_misses(ens)
    associations.to_csv(OUT / "field_drop_associations.csv", index=False)
    misses.to_csv(OUT / "risk_flags.csv", index=False)
    cases(ens, base, record).to_csv(OUT / "failure_cases.csv", index=False)
    print(
        "Scored",
        len(table),
        "member-case and",
        len(ens),
        "ensemble-case rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
