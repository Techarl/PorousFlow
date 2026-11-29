"""Describe fitted hydraulic amplitudes on each population and frozen training-response stratum."""

import argparse
import json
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
    # Offline field-shape diagnostic. Scaling by the actual response is forbidden at inference.
    # A signed shape residual already exists in every saved per-case row.
    if domain == "native":
        train_ids = json.loads(
            (ROOT / "reports/g7_models/native/selection.json").read_bytes()
        )["train_ids"]
        fit = next(
            r
            for r in (ROOT / "reports/g7_native_baselines").glob("*/fit.json")
            if set(json.loads(r.read_bytes())["fit"]["training"]) == set(train_ids)
        )
        floor = json.loads(fit.read_bytes())["fit"]["simple"]["drop_floor"]
    else:
        floor = json.loads((ROOT / "reports/g7_historical/receipt.json").read_bytes())[
            "simple_fits"
        ]["drop_floor"]
    shape_rows = []
    for (part, model, seed), population in all_rows.groupby(["split", "model", "seed"]):
        for label, subset in [
            ("all", population),
            *list(population.groupby("amplitude_bin", observed=True)),
        ]:
            keep = subset[(subset.drop_pred > floor) & (subset.drop_true > floor)]
            ratio = keep.drop_pred / keep.drop_true
            # Relative RMS = sqrt(shape MSE)/(abs(predicted/true drop) * true field RMS).
            relative_unit_shape = np.sqrt(keep.shape_component_mse) / (
                ratio * keep.core_rms_true
            )
            shape_rows.append(
                dict(
                    population=part,
                    model=model,
                    seed=seed,
                    amplitude_stratum=label,
                    n=len(subset),
                    retained=len(keep),
                    excluded=len(subset) - len(keep),
                    training_drop_floor=floor,
                    deployable_core_relative_on_retained=keep.core_rel.mean(),
                    absolute_relative_amplitude_error_on_retained=np.abs(
                        ratio - 1
                    ).mean(),
                    reference_amplitude_restored_shape_relative=relative_unit_shape.mean(),
                )
            )
    pd.DataFrame(shape_rows).to_csv(
        path / "unit_drop_shape_diagnostic.csv", index=False
    )
    print(domain, len(result), "case-weighted calibration rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domain", choices=["g6_diagnostic", "native"])
    main(cli.parse_args().domain)
