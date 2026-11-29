"""Independently verify paired group uncertainty, spread thresholds and selective-prediction errors."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = (0.25, 0.5, 0.75, 1.0)
METRICS = ["core_rmse", "core_rel", "drop_abs", "drop_rel", "R_abs"]


def close(a, b):
    np.testing.assert_allclose(a, b, equal_nan=True, rtol=2e-9, atol=4e-14)


@cache
def cluster_weights(n):
    rng = np.random.default_rng(6101)
    sampled = rng.choice(n, size=(5000, n), replace=True)
    result = np.zeros((5000, n), dtype="f8")
    np.add.at(result, (np.arange(5000)[:, None], sampled), 1)
    return result


def verify_skills(results, members, ensembles):
    rows_checked = 0
    for (role, model, kind), sub in results.groupby(
        ["population", "model", "prediction"]
    ):
        source = ensembles if kind == "ensemble" else members
        src = source[(source.split == role) & (source.model == model)]
        fields = src.groupby(["group_id", "sample_id"])[METRICS].mean()
        groups = fields.groupby("group_id", sort=True).sum()
        for baseline, contrast in sub.groupby("baseline"):
            other = members[(members.split == role) & (members.model == baseline)]
            den = other.set_index(["group_id", "sample_id"]).sort_index()[METRICS]
            if not den.index.equals(fields.index) or len(den) != int(
                contrast.n.iloc[0]
            ):
                raise ValueError("Unpaired baseline skill observations")
            by_group = den.groupby("group_id", sort=True).sum()
            actual = contrast.set_index("metric").loc[METRICS]
            close(actual.skill, 1 - groups.sum(axis=0) / by_group.sum(axis=0))
            close(actual.groups, len(groups))
            if role.startswith("real_dev") or len(groups) < 2:
                if not actual[["low95", "high95"]].isna().all().all():
                    raise ValueError("Unreplicated benefit interval")
            else:
                weights = cluster_weights(len(groups))
                draws = 1 - (weights @ groups.to_numpy()) / (
                    weights @ by_group.to_numpy()
                )
                ci = np.percentile(draws, [2.5, 97.5], axis=0)
                close(actual.low95, ci[0])
                close(actual.high95, ci[1])
            rows_checked += len(contrast)
    if rows_checked != len(results):
        raise ValueError("Omitted skill contrast")
    return rows_checked


def corr(x, y):
    if len(set(x)) == 1 or len(set(y)) == 1:
        return np.nan
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def check_flags(rec, flag, error, high_cut, score_cut):
    high = error > high_cut
    miss = np.count_nonzero((~flag) & high)
    close([rec.error_cutoff, rec.score_cutoff], [high_cut, score_cut])
    close(
        [
            rec.cases,
            rec.high,
            rec.false_negative,
            rec.flagged,
            rec.false_positive,
            rec.accepted,
        ],
        [len(error), high.sum(), miss, flag.sum(), (flag & ~high).sum(), (~flag).sum()],
    )
    close(rec.high_accepted_fraction, miss / (~flag).sum() if np.any(~flag) else np.nan)


def selective(source, members, floor, events, curves, legacy_events, legacy_curves):
    n = ne = nc = nr = 0
    for model, raw in source.groupby("model"):
        data = raw.copy()
        # Check that the ensemble scalar and disagreement came directly from the three members.
        dev = data.split == "dev"
        seed_drop = members[members.model == model].pivot(
            index="sample_id", columns="seed", values="drop_pred"
        )
        if set(seed_drop) != {42, 43, 44}:
            raise ValueError("Incomplete ensemble")
        ds = seed_drop.loc[data.sample_id].to_numpy()
        close(ds.mean(axis=1), data.drop_pred)
        close(ds.std(axis=1, ddof=1), data.drop_spread)
        data["relative_spread"] = data.drop_spread / np.maximum(
            np.abs(data.drop_pred), floor
        )
        # Empirical CDF constructed with a direct count of development values no greater than each score.
        ranks = []
        for ranking in ("relative_spread", "geometry_distance"):
            ranks.append(
                np.mean(
                    data.loc[dev, ranking].to_numpy()[None, :]
                    <= data[ranking].to_numpy()[:, None],
                    axis=1,
                )
            )
        data["combined"] = np.maximum(*ranks)
        for role, cases in data[data.split != "train"].groupby("split"):
            for rank in (
                "drop_spread",
                "relative_spread",
                "geometry_distance",
                "combined",
            ):
                x = cases[rank].to_numpy()
                threshold = np.quantile(data.loc[dev, rank], 0.75)
                for metric in ("drop_abs", "drop_rel", "core_rel"):
                    y = cases[metric].to_numpy()
                    ycut = np.quantile(data.loc[dev, metric], 0.75)
                    key = (model, role, rank, metric)
                    check_flags(events.loc[key], x > threshold, y, ycut, threshold)
                    ne += 1
                    table = curves.loc[key].sort_values("retained")
                    for obs, cov in zip(table.itertuples(), COVERAGE, strict=True):
                        k = int(np.ceil(cov * len(y)))
                        border = np.partition(x, k - 1)[k - 1]
                        earlier = x < border
                        tied = x == border
                        expected = (
                            y[earlier].sum() + (k - earlier.sum()) * y[tied].mean()
                        ) / k
                        close(
                            [
                                obs.retained,
                                obs.coverage,
                                obs.spearman,
                                obs.error,
                                obs.oracle,
                                obs.random_expected,
                            ],
                            [
                                k,
                                k / len(y),
                                corr(x, y),
                                expected,
                                np.sort(y)[:k].mean(),
                                y.mean(),
                            ],
                        )
                        n += 1
            for metric, rank in (
                ("drop_abs", "drop_spread"),
                ("drop_rel", "drop_spread"),
                ("core_rmse", "core_spread"),
                ("core_rel", "core_spread"),
            ):
                y = cases[metric].to_numpy()
                flag = cases[rank].to_numpy() > np.quantile(data.loc[dev, rank], 0.75)
                high = y > np.quantile(data.loc[dev, metric], 0.75)
                missed = np.flatnonzero(high & ~flag)
                obs = legacy_events.loc[model, role, metric]
                close(
                    [
                        obs.dev_error_q75,
                        obs.dev_spread_q75,
                        obs.high,
                        obs.flagged,
                        obs.caught,
                        obs.missed,
                        obs.false_positive,
                        obs.miss_rate,
                    ],
                    [
                        np.quantile(data.loc[dev, metric], 0.75),
                        np.quantile(data.loc[dev, rank], 0.75),
                        high.sum(),
                        flag.sum(),
                        (high & flag).sum(),
                        len(missed),
                        (~high & flag).sum(),
                        len(missed) / high.sum() if high.any() else np.nan,
                    ],
                )
                ids = cases.sample_id.to_numpy()
                worst = next(iter(sorted(missed, key=lambda i: (-y[i], ids[i]))), None)
                if (worst is None and pd.notna(obs.worst_missed)) or (
                    worst is not None and obs.worst_missed != ids[worst]
                ):
                    raise ValueError("Wrong greatest missed error")
                nr += 1
                for ranking in (rank, "geometry_distance", metric):
                    x = cases[ranking].to_numpy()
                    order = np.lexsort((ids, x))
                    for c in COVERAGE:
                        obs = legacy_curves.loc[model, role, metric, ranking, c]
                        k = int(np.ceil(c * len(y)))
                        close(
                            [obs.retained, obs.coverage, obs.mean_error, obs.spearman],
                            [k, k / len(y), y[order[:k]].mean(), corr(x, y)],
                        )
                        nc += 1
    if (ne, n, nr, nc) != (
        len(events),
        len(curves),
        len(legacy_events),
        len(legacy_curves),
    ):
        raise ValueError("Omitted risk rows")
    return {
        "alternative_events": ne,
        "alternative_coverage": n,
        "primary_events": nr,
        "primary_coverage": nc,
    }


def main(domain):
    directory = ROOT / "reports/g7_results" / domain

    def csv(name, keys=None):
        df = pd.read_csv(directory / (name + ".csv"), float_precision="round_trip")
        return df if keys is None else df.set_index(keys).sort_index()

    members = pd.read_parquet(directory / "members.parquet")
    ensembles = pd.read_parquet(directory / "ensembles.parquet")
    training = members[
        (members.seed == 0) & (members.model == "zero") & (members.split == "train")
    ]
    floor = 0.01 * np.median(training.drop_true)
    keys = ["model", "population", "score", "target"]
    counts = selective(
        ensembles,
        members,
        floor,
        csv("alternative_risk_events", keys),
        csv("alternative_risk_coverage", keys),
        csv("missed_errors", ["model", "population", "metric"]),
        csv("risk_coverage", ["model", "population", "metric", "rank", "requested"]),
    )
    counts.update(
        domain=domain,
        train_only_drop_floor=floor,
        paired_baseline_skill_rows=verify_skills(
            csv("paired_baseline_skill"), members, ensembles
        ),
        group_bootstrap_draws=5000,
        group_bootstrap_seed=6101,
    )
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("g6_diagnostic", "native"))
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    with threadpool_limits(1):
        a.output.write_text(
            json.dumps(main(a.domain), indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
