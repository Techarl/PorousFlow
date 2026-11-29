"""Replay a development-fixed selective-solve rule on scored geometries with recorded CPU costs."""

import json
import numpy as np
import pandas as pd

from g7_native_data import ROOT, document


def main():
    out = ROOT / "reports/g7_results/native"
    timing = pd.DataFrame(document(out / "cpu_cost.json")["totals"]).set_index("recipe")
    ensembles = pd.read_parquet(out / "ensembles.parquet")
    results = []
    for name in ("fill_drop", "fill_mixed", "sdf_drop", "cnn_drop"):
        model = ensembles[ensembles.model == name]
        dev = model[model.split == "dev"]
        gate = dev.drop_spread.quantile(0.75)
        for population, g in model.groupby("split"):
            if population in ("train", "dev"):
                continue
            flagged = g.drop_spread > gate
            high = g.drop_abs > dev.drop_abs.quantile(0.75)
            cost = np.array(
                [
                    document(
                        ROOT / "artifacts/g7_reference/labels" / key / "result.json"
                    )["process_wall_s"]
                    for key in g.sample_id
                ]
            )
            # Same host, serial one-thread CPU. Add observed per-case median inference and one model load.
            predicted_seconds = float(
                timing.loc[name, "load_weights_s"]
                + len(g) * timing.loc[name, "median_ensemble_s"]
            )
            charge = float(cost[flagged.to_numpy()].sum())
            results.append(
                dict(
                    model=name,
                    population=population,
                    eligible=len(g),
                    flagged=int(flagged.sum()),
                    uncovered_high_error=int((high & ~flagged).sum()),
                    all_reference_s=cost.sum(),
                    estimated_inference_s=predicted_seconds,
                    actual_flagged_reference_s=charge,
                    estimated_selective_s=predicted_seconds + charge,
                    cost_fraction_of_all_solver=(predicted_seconds + charge)
                    / cost.sum(),
                    surrogate_drop_MAE=g.drop_abs.mean(),
                    selective_drop_MAE=g.drop_abs.where(~flagged, 0).mean(),
                    surrogate_core_RMSE=g.core_rmse.mean(),
                    selective_core_RMSE=g.core_rmse.where(~flagged, 0).mean(),
                    accepted_only_drop_MAE=g.drop_abs[~flagged].mean(),
                    dev_spread_cutoff=gate,
                )
            )
    pd.DataFrame(results).to_csv(out / "selective_solve_cpu_estimate.csv", index=False)
    print(len(results), "population/recipe comparisons")


if __name__ == "__main__":
    main()
