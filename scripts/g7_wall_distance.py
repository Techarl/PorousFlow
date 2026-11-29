"""Localize the matched SDF comparison using native distances to solid and transverse walls."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from g6_study_analysis import cluster_interval
from g7_models import Fixture as NeuralFixture
from g7_native_data import FIX, ROOT, digest, document, selected_split
from g7_predict_baselines import native_cases


def main():
    report = ROOT / "reports/g7_models/native"
    selection = document(report / "selection.json")
    archive = document(report / "evaluation.json")
    if archive["selection_sha256"] != digest(report / "selection.json", text=True):
        raise ValueError("Unmatched archived predictions")
    split = selected_split(selection, "data/metadata/g7_split.json")
    bands = ("0 < d ≤ 1", "1 < d ≤ 2", "2 < d ≤ 4", "4 < d")
    fix = NeuralFixture(FIX.height)
    records = []
    for role in archive["labels"]:
        cases, _ = native_cases({role}, split)
        by_id = {c.meta["sample_id"]: c for c in cases}
        band_by_id = {}
        for key, case in by_id.items():
            distance = fix.features(case.solid)[1].numpy()[FIX.core] * FIX.height
            band = np.searchsorted([1, 2, 4], distance, side="left")
            band_by_id[key] = np.where(case.active[FIX.core], band, -1)
        for recipe in ("fill_drop", "sdf_drop"):
            for seed in (42, 43, 44):
                rel = f"artifacts/g7_models/native/exports/{recipe}-{seed}-{role}.npz"
                if digest(ROOT / rel) != archive["export_sha256"][rel]:
                    raise ValueError("Changed archived field")
                with np.load(ROOT / rel, allow_pickle=False) as data:
                    ids = data["sample_id"].tolist()
                    if len(ids) != len(by_id) or set(ids) != by_id.keys():
                        raise ValueError(
                            "Predictions and references differ in membership"
                        )
                    for key, pred in zip(ids, data["pressure"], strict=True):
                        case = by_id[key]
                        assignment = band_by_id[key]
                        active = assignment >= 0
                        squared = (
                            pred[FIX.core].astype("f8") - case.pressure[FIX.core]
                        ) ** 2
                        counts = np.bincount(assignment[active], minlength=4)
                        sums = np.bincount(
                            assignment[active], weights=squared[active], minlength=4
                        )
                        np.testing.assert_allclose(
                            sums.sum(), np.sum(squared[active]), rtol=1e-12
                        )
                        for i, count in enumerate(counts):
                            if count:
                                records.append(
                                    dict(
                                        sample_id=key,
                                        group_id=case.meta["group_id"],
                                        population=case.meta["split"],
                                        model=recipe,
                                        seed=seed,
                                        band=bands[i],
                                        active_pixels=int(count),
                                        core_area_fraction=count / counts.sum(),
                                        rmse=np.sqrt(sums[i] / count),
                                        fraction_of_core_squared_error=(
                                            sums[i] / sums.sum()
                                            if sums.sum()
                                            else np.nan
                                        ),
                                    )
                                )
    out = ROOT / "reports/g7_results/native"
    rows = pd.DataFrame(records)
    rows.to_parquet(out / "sdf_wall_distance_cases.parquet", index=False)
    summaries = []
    for (pop, band), group in rows.groupby(["population", "band"]):
        panel = group.pivot(
            index=["sample_id", "group_id", "seed"], columns="model", values="rmse"
        )
        difference = (
            (panel.sdf_drop - panel.fill_drop)
            .groupby(level=["sample_id", "group_id"])
            .mean()
        )
        lo, hi = cluster_interval(
            difference, difference.index.get_level_values("group_id")
        )
        summaries.append(
            dict(
                population=pop,
                band=band,
                geometries=len(difference),
                groups=difference.index.get_level_values("group_id").nunique(),
                mean_active_area_fraction=group.core_area_fraction.mean(),
                base_rmse=panel.fill_drop.mean(),
                sdf_rmse=panel.sdf_drop.mean(),
                delta=difference.mean(),
                percent_change=100 * difference.mean() / panel.fill_drop.mean(),
                delta_low95=lo,
                delta_high95=hi,
                base_core_squared_error_fraction=group[
                    group.model == "fill_drop"
                ].fraction_of_core_squared_error.mean(),
                sdf_core_squared_error_fraction=group[
                    group.model == "sdf_drop"
                ].fraction_of_core_squared_error.mean(),
            )
        )
    pd.DataFrame(summaries).to_csv(out / "sdf_wall_distance.csv", index=False)
    print(len(rows), "geometry/member/band observations;", len(summaries), "summaries")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
