"""Compose the descriptive control tables from signed model and numerical reference differences."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/g7_trt_model_controls"
NAMES = {
    "linear_pressure": "Log ridge + linear profile",
    "pod_pressure": "Log ridge + rank-8 POD",
    "fill_drop": "FNO, ordinary",
    "fill_mixed": "FNO, amplitude-balanced",
    "sdf_drop": "FNO, signed distance",
}
FAMILY = {
    "aluminum_foam_CT": "Aluminum foam",
    "carbon_electrode_reconstruction": "Carbon electrode",
}


def label(s):
    return FAMILY.get(s, s)


def num(x):
    return f"{x:.4g}"


def percent(x):
    return f"{100 * x:.2f}%"


def duo(row, metric):
    return (
        percent(getattr(row, "MAC_" + metric))
        + " / "
        + percent(getattr(row, "TRT_" + metric))
    )


def report():
    info = pd.read_csv(OUT / "references.csv")
    pair = pd.read_csv(OUT / "reference_pairs.csv")
    scores = pd.read_csv(OUT / "common_support_pairs.csv")
    hydraulic = pd.read_csv(OUT / "model_hydraulics.csv")
    summary = []
    for (h, mh, name), v in scores.groupby(["TRT_H", "MAC_H", "model"]):
        cases = v.groupby("id").mean(numeric_only=True)
        metrics = [
            "core_rmse",
            "core_relative_l2",
            "absolute_drop",
            "relative_drop",
            "absolute_R",
            "relative_R",
        ]
        summary.append(
            dict(
                TRT_H=h,
                MAC_H=mh,
                model=name,
                assigned_controls=5,
                observed_controls=len(cases),
                member_cases=len(v),
                **{
                    prefix + metric: cases[prefix + metric].mean()
                    for prefix in ("MAC_", "TRT_")
                    for metric in metrics
                },
                signed_drop_changes=int(v.signed_drop_changes_sign.sum()),
                signed_R_changes=int(v.signed_R_changes_sign.sum()),
                controls_with_any_signed_drop_flip=v.groupby("id")
                .signed_drop_changes_sign.any()
                .sum(),
                **{
                    "cases_TRT_" + k + "_above_reference_discrepancy": int(
                        (cases["TRT_error_over_reference_discrepancy_" + k] > 1).sum()
                    )
                    for k in ("core_rmse", "absolute_drop", "absolute_R")
                },
                **{
                    "median_case_TRT_" + k + "_over_reference_discrepancy": cases[
                        "TRT_error_over_reference_discrepancy_" + k
                    ].median()
                    for k in ("core_rmse", "absolute_drop", "absolute_R")
                },
            )
        )
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "paired_summary.csv", index=False, lineterminator="\n")
    lines = [
        "# How the pressure models score against the fixed-density outlet",
        "",
        "Five original numerical controls supplied one geometry each from QSGS, RSPM, Voronoi, aluminum foam and carbon electrode. The controls were excluded from the native model fit and validation sets. Their frozen predictions come from the same 128 × 128 masks. The neural values below average the three prespecified seeds within each geometry, then give each geometry equal weight. All pressure, flow per unit depth and resistance values use common numerical fixture units. [Frozen analysis](../../research/g7_trt_frozen_models.md) · [Formal solver and higher-grid readouts](../../research/g7_trt_frozen_model_followup.md) · [Archived fields and weights](predictions.json)",
        "",
        "## Reference availability",
        "",
        "| Reference | Requested level | Assigned | Passed | Other recorded states |",
        "|---|---|---:|---:|---|",
    ]
    for (method, h), v in info.groupby(["source", "H"], dropna=False):
        counts = v[v.status != "passed"].status.value_counts()
        other = ", ".join(f"{k} × {n}" for k, n in counts.items()) or "—"
        lines.append(
            f"| {method} | {'H' + str(int(h)) if np.isfinite(h) else 'Third level pending'} | {len(v)} | {(v.status == 'passed').sum()} | {other} |"
        )
    lines.extend(
        [
            "",
            "[All assigned levels, exclusions, gauges, actual flows and source hashes](references.csv)",
            "",
            "![Same-height boundary models and successive kinetic grids on the same five controls](reference_discrepancy.png)",
            "",
            "Each marker represents one control and one mesh comparison. For MAC versus TRT, the denominator is the same-height TRT resistance or common-core pressure norm. For TRT versus TRT it is the finer kinetic reference. A cross below zero denotes an unavailable pair. The 5% line locates the registered numerical sensitivity target. [Mesh changes and per-case availability](trt_adjacent_controls.csv) · [Per-case same-grid values](reference_pairs.csv)",
            "",
            "## Same-grid hydraulic and pressure changes",
            "",
            "The MAC and TRT pressures have the same downstream-tap reference. The common-core discrepancy is relative L2 with TRT in the denominator. The resistance column divides the actual TRT-minus-MAC resistance by the TRT value. Each reference uses its own outlet flow. The signed flow discrepancy compares the measured TRT outlet flow with the imposed 32×10⁻⁶. Extra pixels are the TRT-only / MAC-only active core counts.",
            "",
            "| Level | Control | MAC Δp | TRT Δp | MAC R | TRT R | ΔR / TRT R | Core discrepancy | Extra pixels | TRT Q versus imposed |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    same = pair[pair.TRT_H == pair.MAC_H]
    for d in same.sort_values("TRT_H", kind="stable").itertuples():
        q = info[(info.source == "TRT") & (info.H == d.TRT_H) & (info.id == d.id)].iloc[
            0
        ]
        lines.append(
            f"| H{d.TRT_H} | {label(d.family)} | {num(d.MAC_drop)} | {num(d.TRT_drop)} | {num(d.MAC_R)} | {num(d.TRT_R)} | {percent(d.TRT_minus_MAC_R_over_TRT)} | {percent(d.reference_relative_l2_vs_TRT)} | {d.trt_only_core} / {d.mac_only_core} | {percent(q.relative_Q_actual_minus_imposed)} |"
        )
    lines.extend(
        [
            "",
            "[All geometry and mesh pairs, including the production MAC H256 and finer H512 fields](reference_pairs.csv)",
            "",
            "## Effect on model errors",
            "",
            "Each numerical cell with two entries gives MAC / TRT results on the same geometry and the same common-core pixels. Drop and R errors are ordinary absolute relative errors. Each field produces one signed Δp, and each model predicts R with imposed Q. The core / drop counts show how often the three-seed mean TRT model error (RMSE or absolute drop error) exceeds the corresponding difference between solver references. A sign flip means the fixed predictor changes from under- to over-prediction or vice versa between references.",
            "",
            "| TRT H | MAC H | Controls | Model | Core relative L2 | Relative drop error | Relative R error | Model > reference difference, core / drop | Drop / R sign flips (member-cases) |",
            "|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    # Display matched levels and one production comparator for an unmatched third level.
    show = table[
        (table.MAC_H == table.TRT_H)
        | ((~table.TRT_H.isin([128, 256, 512])) & (table.MAC_H == 256))
    ]
    for d in show.itertuples():
        lines.append(
            f"| {d.TRT_H} | {d.MAC_H} | {d.observed_controls}/5 | {NAMES[d.model]} | {duo(d, 'core_relative_l2')} | {duo(d, 'relative_drop')} | {duo(d, 'relative_R')} | {d.cases_TRT_core_rmse_above_reference_discrepancy} / {d.cases_TRT_absolute_drop_above_reference_discrepancy} | {d.signed_drop_changes} / {d.signed_R_changes} of {d.member_cases} |"
        )
    coarse = show[(show.TRT_H == 128) & (show.MAC_H == 128)].set_index("model")
    if len(coarse):
        row = coarse.loc["fill_mixed"]
        ridge = coarse.loc["linear_pressure"]
        lines.extend(
            [
                "",
                f"At H128, amplitude balancing gives mean common-core relative error {percent(row.TRT_core_relative_l2)} against TRT versus {percent(row.MAC_core_relative_l2)} against MAC. The ridge gives {percent(ridge.TRT_core_relative_l2)} versus {percent(ridge.MAC_core_relative_l2)}. Ridge and POD share one predicted Δp by construction. Their signed drop error changes direction in {int(ridge.signed_drop_changes)} of {int(ridge.member_cases)} geometries.",
            ]
        )
    lines.extend(
        [
            "",
            "[Per-control, per-seed error changes and their signs](common_support_pairs.csv) · [All reference pairs and seed-averaged summaries](paired_summary.csv) · [Own-support and common-unit hydraulic errors](own_support.csv)",
            "",
            "## Fixed model drops for each control",
            "",
            "| Control | Ridge / POD | FNO ordinary | FNO balanced | FNO signed distance |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for fam, d in hydraulic.groupby("family", sort=False):
        vals = d.groupby("model")["drop"].mean()
        lines.append(
            f"| {label(fam)} | {num(vals.linear_pressure)} | {num(vals.fill_drop)} | {num(vals.fill_mixed)} | {num(vals.sdf_drop)} |"
        )
    lines.extend(
        [
            "",
            "[All 55 signed predictions, imposed Q and R](model_hydraulics.csv)",
            "",
            "## Replay",
            "",
            "Run from the repository root after restoring the native masks, frozen weights, MAC controls and the available native TRT source arrays. `--verify` reconstructs the actual 55 predictions from weights. The comparison command scores their archived bytes and checks the original fields and worker fingerprints. The reference table includes the union of the five requested controls at every registered stage.",
            "",
            "```powershell",
            "python scripts/g7_trt_control_predictions.py --verify",
            "python scripts/g7_trt_model_compare.py",
            "```",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    report()
