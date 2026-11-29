"""Show geometry, shared-scale references and predictions in the hardest sealed cases."""

import argparse
from collections import defaultdict

import matplotlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from g7_native_data import FIX, ROOT, digest, document, read_case

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def mean_fields(records, role, recipe, key):
    arrays = []
    for s in (42, 43, 44):
        rel = f"artifacts/g7_models/native/exports/{recipe}-{s}-{role}.npz"
        if digest(ROOT / rel) != records["export_sha256"][rel]:
            raise ValueError("Changed export")
        with np.load(ROOT / rel, allow_pickle=False) as f:
            idx = f["sample_id"].tolist().index(key)
            arrays.append(f["pressure"][idx])
    return np.mean(arrays, axis=0, dtype="f8")


def main():
    base = ROOT / "reports/g7_results/native"
    figdir = base / "figures"
    figdir.mkdir(exist_ok=True, parents=True)
    ref = ROOT / "artifacts/g7_reference/labels"
    records = document(ROOT / "reports/g7_models/native/evaluation.json")
    split = {
        r["sample_id"]: r
        for r in document(ROOT / "data/metadata/g7_split.json")["rows"]
    }
    ensemble = pd.read_parquet(base / "ensembles.parquet")
    kept = ensemble[
        (ensemble.model == "fill_drop") & ~ensemble.split.isin(["train", "dev"])
    ]
    selected = defaultdict(list)
    for pop, group in kept.groupby("split"):
        for metric in ("drop_abs", "core_rel"):
            row = group.sort_values(
                [metric, "sample_id"], ascending=[False, True]
            ).iloc[0]
            selected[(pop, row.sample_id)].append(metric)
    data = []
    for (pop, key), why in selected.items():
        row = split[key]
        c = read_case(row, ref / key)
        preds = {
            arm: mean_fields(records, row["split"], arm, key)
            for arm in ("fill_drop", "fill_mixed", "sdf_drop")
        }
        q = ensemble[
            (ensemble.sample_id == key) & (ensemble.model == "fill_drop")
        ].iloc[0]
        np.testing.assert_allclose(FIX.drop(preds["fill_drop"]), q.drop_pred)
        p = c.pressure
        active = c.active
        base_pred = preds["fill_drop"]
        mixed = preds["fill_mixed"]
        low = min(t[active].min() for t in (p, base_pred, mixed))
        hi = max(t[active].max() for t in (p, base_pred, mixed))
        resid = mixed - p
        limit = max(abs(resid[active]).max(), 1e-20)
        fig, axes = plt.subplots(1, 5, figsize=(14.4, 3.3), constrained_layout=True)
        panels = [
            ("Native geometry", c.solid, None, "Greys", 0, 1),
            ("Reference", p, ~active, "viridis", low, hi),
            ("Core + drop FNO", base_pred, ~active, "viridis", low, hi),
            ("Amplitude-balanced FNO", mixed, ~active, "viridis", low, hi),
            ("Balanced − reference", resid, ~active, "RdBu_r", -limit, limit),
        ]
        for ax, (title, field, mask, cmap, lo, high) in zip(axes, panels, strict=True):
            pal = plt.get_cmap(cmap).copy()
            pal.set_bad("#d4d4d4")
            pixels = field.T if mask is None else np.ma.array(field.T, mask=mask.T)
            im = ax.imshow(pixels, origin="lower", cmap=pal, vmin=lo, vmax=high)
            if mask is not None:
                fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.85, pad=0.10)
            for left, right in (FIX.inlet_tap, FIX.outlet_tap):
                ax.axvspan(left - 0.5, right - 0.5, fc="none", ec="#e3992e", lw=0.8)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("native x (cell)")
        axes[0].set_ylabel("native y (cell)")
        fig.suptitle(
            f"{key}   |   {pop}   |   true Δp {FIX.drop(p):.3g}, core + drop {FIX.drop(base_pred):.3g}, balanced {FIX.drop(mixed):.3g}"
        )
        fig.savefig(figdir / (key + ".png"), dpi=145)
        plt.close(fig)
        data.append(
            dict(
                population=pop,
                id=key,
                selected_for="+".join(why),
                porosity=c.meta["porosity"],
                throat=c.meta["widest_path_clearance_px"],
                Q=c.flux,
                R_true=FIX.drop(p) / c.flux,
                drop_true=FIX.drop(p),
                drop_relative=q.drop_rel,
                **{
                    arm + "_predicted_drop": FIX.drop(field)
                    for arm, field in preds.items()
                },
                figure=(figdir / (key + ".png")).relative_to(ROOT).as_posix(),
            )
        )
    pd.DataFrame(data).to_csv(base / "failure_cases.csv", index=False)
    print(len(data), "failure cases", flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
