"""Compare geometry-only baselines across exactly the registered nested training prefixes."""

import argparse
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

from g7_native_data import FIX, ROOT, document, digest
from g7_predict_baselines import fit_from, native_cases
from g7_scoring import score


def main(split):
    rows = document(split)
    train, _ = native_cases({"train"}, split)
    dev, _ = native_cases({"dev"}, split)
    initial_fit = document(ROOT / "reports/g7_native_baselines/initial/fit.json")[
        "fit"
    ]["simple"]
    cuts = np.array(initial_fit["bin_edges"]["amplitude"])
    floor = initial_fit["drop_floor"]
    output = []
    for prefix in rows["nested_train_sizes"]:
        kept = [c for c in train if c.meta["prefix_rank"] <= prefix]
        fit, shape = fit_from(kept)
        for c in dev:
            for model, field in (
                (
                    "geometry_log_ridge_profile",
                    fit.predict("geometry_log_ridge_profile", c),
                ),
                ("geometry_amplitude_pod", shape.predict(c)),
            ):
                r = score(c, field, model, 0, fit)
                output.append(
                    dict(
                        split_sha256=digest(split, text=True),
                        assigned_prefix=prefix,
                        qualified=len(kept),
                        training_groups=len({k.meta["group_id"] for k in kept}),
                        dev_id=c.meta["sample_id"],
                        dev_group=c.meta["group_id"],
                        model=model,
                        amplitude_bin=int(np.searchsorted(cuts, r["drop_true"])),
                        core_rmse=r["core_rmse"],
                        drop_abs=r["drop_abs"],
                        core_rel=r["core_rmse"] / max(r["core_rms_true"], floor),
                        drop_rel=r["drop_abs"] / max(r["drop_true"], floor),
                    )
                )
    frame = pd.DataFrame(output)
    out = ROOT / "reports/g7_native_baselines" / "learning_curve"
    out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out / "dev_cases.csv", index=False)
    result = []
    for (n, model), g in frame.groupby(["assigned_prefix", "model"]):
        b = (g.core_rel + g.drop_rel).groupby(g.amplitude_bin).mean()
        result.append(
            dict(
                assigned_prefix=n,
                qualified=int(g.qualified.iloc[0]),
                training_groups=int(g.training_groups.iloc[0]),
                model=model,
                absolute=float((g.core_rmse + g.drop_abs).mean()),
                balanced=float(b.mean()),
                core_rmse=g.core_rmse.mean(),
                core_rel=g.core_rel.mean(),
                drop_abs=g.drop_abs.mean(),
                drop_rel=g.drop_rel.mean(),
            )
        )
    summary = pd.DataFrame(result)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", type=Path, default=ROOT / "data/metadata/g7_split.json")
    with threadpool_limits(2):
        main(cli.parse_args().split)
