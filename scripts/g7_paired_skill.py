"""Paired baseline skill and enrolled matched-geometry comparisons for sealed predictions."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from g6_study_analysis import cluster_interval


def skill_intervals(members, ensembles):
    """Compare the same cases, preserving seed pairing within each resampled group."""
    out = []
    baselines = ("zero", "geometry_log_ridge_profile", "geometry_amplitude_pod")
    metrics = ("core_rmse", "core_rel", "drop_abs", "drop_rel", "R_abs")
    for population, reference in members[members.seed == 0].groupby("split"):
        for kind, source in (("member_mean", members), ("ensemble", ensembles)):
            sub = source[(source.split == population) & (source.seed != 0)]
            for model, rows in sub.groupby("model"):
                key = ["sample_id", "group_id"]
                per_case = rows.groupby(key)[list(metrics)].mean().sort_index()
                for baseline in baselines:
                    base = (
                        reference[reference.model == baseline]
                        .set_index(key)
                        .sort_index()
                    )
                    if not base.index.equals(per_case.index):
                        raise ValueError("Unpaired geometry for baseline skill")
                    group = per_case.index.get_level_values("group_id")
                    denom = base[list(metrics)]
                    ratio = 1 - per_case.sum() / denom.sum()
                    a = per_case.groupby(group).sum().to_numpy()
                    b = denom.groupby(group).sum().to_numpy()
                    intervals = np.full((2, len(metrics)), np.nan)
                    if len(a) > 1 and not population.startswith("real_dev"):
                        rng = np.random.default_rng(6101)
                        draws = rng.integers(len(a), size=(5000, len(a)))
                        intervals = np.quantile(
                            1 - a[draws].sum(axis=1) / b[draws].sum(axis=1),
                            [0.025, 0.975],
                            axis=0,
                        )
                    for j, metric in enumerate(metrics):
                        out.append(
                            dict(
                                population=population,
                                prediction=kind,
                                model=model,
                                baseline=baseline,
                                metric=metric,
                                n=len(per_case),
                                groups=len(a),
                                skill=ratio[metric],
                                low95=intervals[0, j],
                                high95=intervals[1, j],
                            )
                        )
    return pd.DataFrame(out)


def matched_geometry(ensembles, registrations):
    """Keep the original ID/Voronoi porosity pairs and the within-ordinal topology matches."""
    rows = pd.DataFrame(registrations).set_index("sample_id")
    candidates = (
        rows[rows.split == "test_family"].reset_index().set_index("prefix_rank")
    )
    planned = []
    for idx, row in rows.iterrows():
        if row.split == "test_id":
            planned.append(
                ("matched_porosity", idx, candidates.loc[row.prefix_rank, "sample_id"])
            )
        elif row.split == "test_topology":
            planned.append(("shared_ordinal_topology", row.paired_main_family_id, idx))
    detail = []
    metrics = ("core_rel", "drop_rel", "core_rmse", "drop_abs", "R_true")
    for model, frame in ensembles.groupby("model"):
        frame = frame.set_index("sample_id")
        for contrast, left, right in planned:
            a, b = rows.loc[left], rows.loc[right]
            result = dict(
                contrast=contrast,
                model=model,
                left=left,
                right=right,
                group_left=a.group_id,
                group_right=b.group_id,
                porosity_left=a.porosity,
                porosity_right=b.porosity,
                throat_left=a.clearance_px,
                throat_right=b.clearance_px,
                eligible_left=left in frame.index,
                eligible_right=right in frame.index,
            )
            if left in frame.index and right in frame.index:
                for metric in metrics:
                    result[metric + "_difference"] = (
                        frame.at[right, metric] - frame.at[left, metric]
                    )
            detail.append(result)
    detail = pd.DataFrame(detail)
    stats = []
    for (model, contrast), group in detail.groupby(["model", "contrast"]):
        both = group[group.eligible_left & group.eligible_right]
        for metric in metrics:
            differences = both[metric + "_difference"]
            lo, hi = cluster_interval(differences, both.group_right)
            stats.append(
                dict(
                    model=model,
                    contrast=contrast,
                    metric=metric,
                    planned=len(group),
                    paired=len(both),
                    right_minus_left=differences.mean(),
                    low95=lo,
                    high95=hi,
                )
            )
    return detail, pd.DataFrame(stats)


def field_drop_association(ensembles):
    records = []
    for (model, split), group in ensembles.groupby(["model", "split"]):
        for field, drop in (("core_rmse", "drop_abs"), ("core_rel", "drop_rel")):
            rank = (
                spearmanr(group[field], group[drop]).statistic
                if len(group) > 2
                else np.nan
            )
            records.append(
                dict(
                    model=model,
                    population=split,
                    n=len(group),
                    field=field,
                    hydraulic=drop,
                    spearman=rank,
                )
            )
    return pd.DataFrame(records)
