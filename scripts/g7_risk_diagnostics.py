"""Test fixed development-calibrated abstention scores against observed errors."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def analyze(ensembles, floor):
    curves, events = [], []
    for model, source in ensembles.groupby("model"):
        data = source.copy()
        data["relative_spread"] = data.drop_spread / np.maximum(
            data.drop_pred.abs(), floor
        )
        dev = data[data.split == "dev"]
        for col in ("relative_spread", "geometry_distance"):
            vals = np.sort(dev[col].to_numpy())
            # Frozen development empirical CDF; evaluate candidate geometry or predictions alone.
            data[col + "_rank"] = np.searchsorted(vals, data[col], side="right") / len(
                vals
            )
        data["combined"] = data[["geometry_distance_rank", "relative_spread_rank"]].max(
            axis=1
        )
        dev = data[data.split == "dev"]
        for rank in ("drop_spread", "relative_spread", "geometry_distance", "combined"):
            threshold = dev[rank].quantile(0.75)
            for target in ("drop_abs", "drop_rel", "core_rel"):
                error_threshold = dev[target].quantile(0.75)
                for part, rows in data[~data.split.isin(["train"])].groupby("split"):
                    flag = rows[rank] > threshold
                    high = rows[target] > error_threshold
                    false_negative = int((high & ~flag).sum())
                    events.append(
                        dict(
                            model=model,
                            population=part,
                            score=rank,
                            target=target,
                            score_cutoff=threshold,
                            error_cutoff=error_threshold,
                            cases=len(rows),
                            high=int(high.sum()),
                            false_negative=false_negative,
                            flagged=int(flag.sum()),
                            false_positive=int((~high & flag).sum()),
                            accepted=int((~flag).sum()),
                            high_accepted_fraction=false_negative
                            / max(int((~flag).sum()), 1)
                            if (~flag).sum()
                            else np.nan,
                        )
                    )
                    # Average tied scores at a coverage cut in expectation over their random ordering.
                    order = rows.groupby(rank)[target].agg(["size", "sum"]).sort_index()
                    counts = order["size"].to_numpy()
                    mean = order["sum"].to_numpy() / counts
                    earlier = np.r_[0, counts.cumsum()[:-1]]
                    rho = (
                        spearmanr(rows[rank], rows[target]).statistic
                        if rows[rank].nunique() > 1 and rows[target].nunique() > 1
                        else np.nan
                    )
                    for cov in (0.25, 0.5, 0.75, 1.0):
                        kept = max(1, int(np.ceil(cov * len(rows))))
                        weights = np.clip(kept - earlier, 0, counts)
                        curves.append(
                            dict(
                                model=model,
                                population=part,
                                score=rank,
                                target=target,
                                retained=kept,
                                coverage=kept / len(rows),
                                spearman=rho,
                                error=np.dot(weights, mean) / kept,
                                random_expected=rows[target].mean(),
                                oracle=rows[target].nsmallest(kept).mean(),
                            )
                        )
    return pd.DataFrame(events), pd.DataFrame(curves)
