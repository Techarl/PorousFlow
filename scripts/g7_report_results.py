"""Render population-specific absolute ability and paired ablations from sealed assessment tables."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def format_number(v):
    if pd.isna(v):
        return "—"
    if isinstance(v, (int, float)):
        if v == 0:
            return "0"
        return f"{v:.3g}"
    return str(v).replace("|", "\\|")


def table(frame, columns):
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    for row in frame[list(columns)].itertuples(index=False, name=None):
        lines.append("| " + " | ".join(format_number(v) for v in row) + " |")
    return "\n".join(lines)


def main(domain):
    folder = ROOT / "reports/g7_results" / domain
    means = pd.read_csv(folder / "absolute_and_relative.csv")
    effects = pd.read_csv(folder / "paired_effects.csv")
    risks = pd.read_csv(folder / "missed_errors.csv")
    associations = pd.read_csv(folder / "field_drop_association.csv")
    ens = pd.read_csv(folder / "ensemble_by_bin.csv")
    ensemble_means = ens[ens.binning == "all"]
    selected = json.loads(
        (ROOT / "reports/g7_models" / domain / "selection.json").read_bytes()
    )
    populations = sorted(
        means.split.unique(), key=lambda k: (k not in ("test_family", "test_id"), k)
    )
    headline = (
        "Native-resolution geometry"
        if domain == "native"
        else "Historical coarse geometry"
    )
    lines = [
        f"# {headline} — matched model comparisons",
        "",
        f"Each neural member received {selected['updates']:,} updates on {len(selected['train_ids'])} qualified training geometries. Checkpoint selection used {len(selected['dev_ids'])} qualified development cases. In member tables, compute per-case errors first, then take the mean over cases and seeds. Ensemble tables average pressure fields first. Positive skill means a lower error than the named baseline on the same geometries.",
        "",
        "Pressure errors use this fixture's common numerical pressure units. R is fixed-tap pressure difference divided by actual integrated flow for the reference, and by prescribed flow for predictions. The zero predictor gives unit ordinary relative core L2. A single material parent has no across-parent interval. The group bootstrap averages the three paired seed differences within each case and draws whole geometry groups 5,000 times.",
        "",
        "[Per-seed, tail and binned results](skill_by_member_and_bin.csv) · [Full field and flow](field_and_flow_summary.csv) · [Paired baseline skill and intervals](paired_baseline_skill.csv) · [Amplitude/shape error decomposition](amplitude_and_shape_mse.csv)",
        "",
        "## Registered ablations",
        "",
        "Negative differences favor the candidate. Both primary endpoints are shown for every synthetic held-out population. The complete table retains secondary effects, relative endpoints and development parents. A reported interval applies within that population, without multiplicity correction.",
        "",
    ]
    a = effects[
        effects.population.str.startswith("test")
        & (effects.order == "primary")
        & effects.metric.isin(["core_rmse", "drop_abs"])
    ].copy()
    lines += [
        table(
            a,
            dict(
                population="Population",
                comparison="Change",
                metric="Endpoint",
                n="Cases",
                baseline="Base",
                candidate="Candidate",
                percent_change="Δ %",
                low95="Δ low 95%",
                high95="Δ high 95%",
                all_seeds_lower="All seeds lower",
            ),
        ),
        "",
        "[Complete paired effects including full → core → core + drop](paired_effects.csv)",
    ]
    for split in populations:
        g = means[means.split == split]
        lines += [
            "",
            f"## {split}",
            "",
            "Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.",
            "",
            table(
                g,
                dict(
                    model="Model",
                    n="Cases",
                    core_rmse="Core RMSE",
                    core_rel="Core rel. L2",
                    full_rmse="Full RMSE",
                    drop_mae="Drop MAE",
                    drop_rel="Drop rel.",
                    drop_relative_p90="Drop rel. p90",
                    resistance_mae="R MAE",
                    negative_drop_rate="Negative drop fraction",
                ),
            ),
            "",
        ]
        sel = ensemble_means[
            (ensemble_means.split == split)
            & ensemble_means.model.isin(
                ("fill_drop", "fill_mixed", "sdf_drop", "cnn_drop")
            )
        ]
        if len(sel):
            lines += [
                "Three-member field averages.",
                "",
                table(
                    sel,
                    dict(
                        model="Model",
                        core_rel="Core rel. L2",
                        drop_mae="Drop MAE",
                        drop_rel="Drop rel.",
                        core_rel_skill_vs_geometry_log_ridge_profile="Field rel. skill vs ridge",
                        drop_rel_skill_vs_geometry_log_ridge_profile="Drop rel. skill vs ridge",
                    ),
                ),
            ]
        if split != "train":
            r = risks[
                (risks.population == split)
                & (risks.model == "fill_mixed")
                & risks.metric.isin(["drop_abs", "drop_rel", "core_rel"])
            ]
            lines += [
                "",
                "Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.",
                "",
                table(
                    r,
                    dict(
                        metric="Error",
                        n="Cases",
                        high="High error",
                        flagged="Flagged",
                        caught="Caught",
                        missed="Missed",
                        false_positive="False positive",
                        miss_rate="Miss rate",
                    ),
                ),
            ]
    lines += [
        "",
        "[Actual risk–coverage and reference-oracle ordering](risk_coverage.csv) · [Development-ranked geometry and spread](alternative_risk_events.csv) · [Field/drop association](field_drop_association.csv).",
    ]
    if domain == "native":
        lines += [
            "",
            "[Porosity-matched family differences, within-ordinal topology challenge and attrition](matched_geometry_effects.csv) · [Enrollment pair identities](matched_geometry_cases.csv)",
        ]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(folder / "results.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("g6_diagnostic", "native"))
    main(p.parse_args().domain)
