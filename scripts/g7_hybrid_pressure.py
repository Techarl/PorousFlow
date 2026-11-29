"""Score fixed FNO residuals with the same geometry-predicted tap amplitude."""

import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from g6_study_analysis import cluster_interval
from g7_native_data import FIX, ROOT, digest, document, selected_split
from g7_predict_baselines import native_cases, restore_fit
from g7_scoring import Case, score


def replace_linear_amplitude(field, case, fit):
    """No label argument. Replace exactly the unit-profile coefficient measured by the taps."""
    g = Case(case.meta, case.solid, case.active, np.empty(0), np.nan)
    baseline = fit.predict("geometry_log_ridge_profile", g)
    amp = fit.fixture.drop(baseline)
    d = fit.fixture.drop(field)
    unit = np.where(g.active, fit.fixture.unit_profile(g.solid), 0)
    adjusted = np.asarray(field, dtype="f8") + (amp - d) * unit
    np.testing.assert_allclose(fit.fixture.drop(adjusted), amp, rtol=5e-11, atol=1e-13)
    return adjusted, baseline


def main(tag, recipe):
    folder = ROOT / "reports/g7_models/native"
    seal = document(folder / "selection.json")
    rec = document(folder / "evaluation.json")
    if rec["selection_sha256"] != digest(folder / "selection.json", text=True):
        raise ValueError("Changed selection")
    split = selected_split(seal, "data/metadata/g7_split.json")
    fit, _, f = restore_fit(tag)
    if set(f["fit"]["training"]) != set(seal["train_ids"]):
        raise ValueError("Unequal baseline and neural memberships")
    rows = []
    for role in rec["labels"]:
        cases, _ = native_cases({role}, split)
        by_id = {c.meta["sample_id"]: c for c in cases}
        for seed in (42, 43, 44):
            name = f"artifacts/g7_models/native/exports/{recipe}-{seed}-{role}.npz"
            if digest(ROOT / name) != rec["export_sha256"][name]:
                raise ValueError("Changed primary pressure export")
            with np.load(ROOT / name, allow_pickle=False) as file:
                ids = file["sample_id"].tolist()
                if set(ids) != set(by_id):
                    raise ValueError("Primary and hybrid populations differ")
                for key, field in zip(ids, file["pressure"], strict=True):
                    c = by_id[key]
                    hybrid, profile = replace_linear_amplitude(field, c, fit)
                    for model, p in (
                        (f"{recipe}_neural", field),
                        ("geometry_amplitude_neural_residual", hybrid),
                        ("geometry_amplitude_linear_profile", profile),
                    ):
                        rows.append(score(c, p, model, seed, fit))
    out = ROOT / "reports/g7_results/native"
    df = pd.DataFrame(rows)
    stem = "geometry_amplitude_neural_shape"
    if recipe != "fill_drop":
        stem += "_" + recipe
    df.to_parquet(out / (stem + ".parquet"), index=False)
    records = []
    for pop, sub in df.groupby("split"):
        for metric in ("core_rel", "core_rmse", "full_rmse", "drop_abs", "drop_rel"):
            panel = sub.pivot(
                index=["sample_id", "group_id", "seed"], columns="model", values=metric
            )
            new = panel.geometry_amplitude_neural_residual
            for baseline in (f"{recipe}_neural", "geometry_amplitude_linear_profile"):
                differences = (
                    (new - panel[baseline])
                    .groupby(level=["sample_id", "group_id"])
                    .mean()
                )
                lo, hi = cluster_interval(
                    differences, differences.index.get_level_values("group_id")
                )
                records.append(
                    dict(
                        population=pop,
                        comparison=baseline,
                        metric=metric,
                        cases=len(differences),
                        base=panel[baseline].mean(),
                        hybrid=new.mean(),
                        delta=differences.mean(),
                        delta_low95=lo,
                        delta_high95=hi,
                    )
                )
    pd.DataFrame(records).to_csv(out / (stem + ".csv"), index=False)
    print(len(df), "paired residual/amplitude scores")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tag", choices=("initial", "expanded"), default="expanded")
    recipes = ("fill_drop", "sdf_drop", "fill_mixed")
    cli.add_argument("--recipe", choices=(*recipes, "all"), default="fill_drop")
    args = cli.parse_args()
    with threadpool_limits(2):
        for recipe in recipes if args.recipe == "all" else (args.recipe,):
            main(args.tag, recipe)
