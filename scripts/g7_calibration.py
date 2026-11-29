"""Describe fitted hydraulic amplitudes on each population and frozen training-response stratum."""

import argparse
import numpy as np
import pandas as pd

from g7_native_data import ROOT


def main(domain):
    path = ROOT / "reports/g7_results" / domain
    all_rows = pd.concat(
        [
            pd.read_parquet(path / "members.parquet"),
            pd.read_parquet(path / "ensembles.parquet"),
        ],
        ignore_index=True,
    )
    result = []
    for (pop, arm, seed), rows in all_rows.groupby(["split", "model", "seed"]):
        for label, group in [
            ("all", rows),
            *list(rows.groupby("amplitude_bin", observed=True)),
        ]:
            x = group.drop_true.to_numpy()
            y = group.drop_pred.to_numpy()
            positive = y > 0
            slope = np.nan
            intercept = np.nan
            if np.std(x) > 0 and len(group) >= 3:
                xc = x - x.mean()
                slope = np.dot(xc, y - y.mean()) / np.dot(xc, xc)
                intercept = y.mean() - slope * x.mean()
            result.append(
                dict(
                    population=pop,
                    model=arm,
                    seed=seed,
                    amplitude_stratum=label,
                    cases=len(x),
                    geometry_groups=group.group_id.nunique(),
                    true_min=x.min(),
                    true_median=np.median(x),
                    true_max=x.max(),
                    predicted_median=np.median(y),
                    mean_true=x.mean(),
                    mean_predicted=y.mean(),
                    slope=slope,
                    intercept=intercept,
                    pred_to_true_median=float(np.median(y / x)),
                    positive_log_ratio_median=np.median(
                        np.log(y[positive] / x[positive])
                    )
                    if positive.any()
                    else np.nan,
                    negative=int((y < 0).sum()),
                    zero=int((y == 0).sum()),
                    mean_relative_error=group.drop_rel.mean(),
                    mean_absolute_error=group.drop_abs.mean(),
                    p90_relative_error=group.drop_rel.quantile(0.9),
                    core_relative=group.core_rel.mean(),
                )
            )
    pd.DataFrame(result).to_csv(path / "amplitude_calibration.csv", index=False)
    print(domain, len(result), "case-weighted calibration rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domain", choices=["g6_diagnostic", "native"])
    main(cli.parse_args().domain)
