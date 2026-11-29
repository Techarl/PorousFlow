"""Track enrollment, numerical failures, geometry coverage and hydraulic response ranges."""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from g7_native_data import ROOT, document, selected_split


def main(stage):
    split = ROOT / "data/metadata/g7_split.json"
    if stage == "all":
        if not (ROOT / "reports/g7_models/native/evaluation.json").exists():
            raise ValueError(
                "Final model evaluation seal required for new-case statistics"
            )
        split = selected_split(
            document(ROOT / "reports/g7_models/native/selection.json"), split
        )
    records = []
    for r in document(split)["rows"]:
        if stage == "fit" and r["split"] not in ("train", "dev"):
            continue
        key = r["sample_id"]
        res = document(ROOT / "artifacts/g7_reference/labels" / key / "result.json")
        level = r["metrics"]["128"]
        records.append(
            dict(
                sample_id=key,
                split=r["split"]
                if r["split"] != "real_dev"
                else "real_dev/" + r["family"],
                family=r["family"],
                group_id=r["group_id"],
                status=res["status"],
                porosity=r["porosity"],
                native_throat=level["clearance_px"],
                through_fraction=level["through_fraction"],
                lost_at_32=bool(
                    level["face_spans"] and not r["metrics"]["32"]["face_spans"]
                ),
                actual_drop=res.get("drop"),
                actual_Q=res.get("Q"),
                actual_R=res.get("R"),
                equivalent_density_excursion=res.get("equivalent_density_excursion"),
            )
        )
    df = pd.DataFrame(records)
    tr = df[(df.split == "train") & (df.status == "passed")]
    # Freeze amplitude bins and nearest-geometry distances with qualified training data alone.
    edges = tr.actual_drop.quantile([1 / 3, 2 / 3]).to_numpy()
    df["response_bin"] = [
        ("weak", "middle", "strong")[np.searchsorted(edges, x)]
        if np.isfinite(x)
        else "unknown"
        for x in df.actual_drop
    ]
    df["outside_train_amplitude_range"] = (df.actual_drop < tr.actual_drop.min()) | (
        df.actual_drop > tr.actual_drop.max()
    )
    for name in ("porosity", "native_throat", "through_fraction"):
        df["outside_train_" + name] = (df[name] < tr[name].min()) | (
            df[name] > tr[name].max()
        )
    df["throat_group"] = np.where(df.native_throat <= 1, "one-pixel", "wider")
    summary = []
    for cols in (
        ["split"],
        ["split", "family"],
        ["split", "throat_group"],
        ["split", "response_bin"],
    ):
        for key, g in df.groupby(cols):
            key = key if isinstance(key, tuple) else (key,)
            a = g[g.status == "passed"]
            failed = g[g.status != "passed"]
            rank = (
                spearmanr(a.native_throat, a.actual_R).statistic
                if len(a) > 2 and a.native_throat.nunique() > 1
                else np.nan
            )
            summary.append(
                dict(
                    selection=" / ".join(cols),
                    population=" / ".join(key),
                    enrolled=len(g),
                    groups_enrolled=g.group_id.nunique(),
                    qualified=len(a),
                    groups_qualified=a.group_id.nunique(),
                    failed=len(failed),
                    qualified_fraction=len(a) / len(g),
                    lost_at32=int(g.lost_at_32.sum()),
                    passed_R_min=a.actual_R.min(),
                    passed_R_median=a.actual_R.median(),
                    passed_R_max=a.actual_R.max(),
                    failed_R_min=failed.actual_R.min(),
                    failed_R_median=failed.actual_R.median(),
                    failed_R_max=failed.actual_R.max(),
                    passed_drop_min=a.actual_drop.min(),
                    passed_drop_median=a.actual_drop.median(),
                    passed_drop_max=a.actual_drop.max(),
                    passed_Q_min=a.actual_Q.min(),
                    passed_Q_max=a.actual_Q.max(),
                    density_gate_failed=int(
                        (failed.equivalent_density_excursion >= 0.01).sum()
                    ),
                    passed_outside_training_drop=int(
                        a.outside_train_amplitude_range.sum()
                    ),
                    passed_outside_training_porosity=int(
                        a.outside_train_porosity.sum()
                    ),
                    passed_outside_training_throat=int(
                        a.outside_train_native_throat.sum()
                    ),
                    passed_outside_training_through_fraction=int(
                        a.outside_train_through_fraction.sum()
                    ),
                    within_group_throat_R_spearman=rank,
                )
            )
    out = ROOT / "reports/g7_reference" / ("coverage_" + stage)
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / "cases.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    flag_rows = []
    for part, g in df.groupby("split"):
        flagged = g.native_throat <= 1
        failed = g.status != "passed"
        tp = int((flagged & failed).sum())
        fn = int((~flagged & failed).sum())
        fp = int((flagged & ~failed).sum())
        tn = int((~flagged & ~failed).sum())
        flag_rows.append(
            dict(
                population=part,
                n=len(g),
                failed=int(failed.sum()),
                flagged=int(flagged.sum()),
                caught=tp,
                missed=fn,
                false_positive=fp,
                true_negative=tn,
                failure_recall=tp / (tp + fn) if tp + fn else np.nan,
                flagged_failure_rate=tp / (tp + fp) if tp + fp else np.nan,
            )
        )
    pd.DataFrame(flag_rows).to_csv(out / "one_pixel_gate_screen.csv", index=False)
    print(stage, len(df), len(tr), len(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "all"])
    main(p.parse_args().stage)
