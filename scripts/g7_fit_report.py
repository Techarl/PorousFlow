"""Render the measured optimization and sample-coverage evidence for the trained neural models."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from g6_models import ROOT
from g7_training_data import locations


def read(path):
    return json.loads(path.read_bytes())


def main(domain):
    _, report, _ = locations(domain)
    seal = read(report / "selection.json")
    n = len(seal["train_ids"])
    rows = []
    for m in seal["members"]:
        row = {
            "recipe": m["recipe"],
            "seed": m["seed"],
            "updates": m["steps"],
            "chosen": m["selected_step"],
            "epoch_exposures": m["epochs_started"],
            "GPU_job_fit_s": m["wall_seconds"],
            "parameters": m["parameters"],
        }
        for split, v in m["metrics"].items():
            for k in (
                "core_rmse",
                "core_relative",
                "drop_mae",
                "drop_relative",
                "balanced",
                "absolute",
                "negative_drop_rate",
            ):
                row[f"{split}_{k}"] = v[k]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(report / "fit_summary.csv", index=False)
    curve_files = list(report.glob("expanded_curve_*.json"))
    curve_files = sorted(curve_files, key=lambda f: int(f.stem.rsplit("_", 1)[1]))
    curve_file = (
        curve_files[-1]
        if curve_files
        else report
        / ("base_curve.json" if domain == "native" else "learning_curve.json")
    )
    curve = read(curve_file)
    scores = {int(n): r for n, r in curve["scores"].items()}
    sizes = sorted(scores)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), constrained_layout=True)
    for ax, key, y in zip(
        axes,
        ("absolute", "balanced"),
        (
            "Core RMSE + drop MAE\n(common pressure units)",
            "Relative field + drop error\n(equal stratum weight)",
        ),
    ):
        ax.plot(sizes, [scores[n][key] for n in sizes], marker="o", color="#23766d")
        ax.grid(axis="y", alpha=0.22)
        ax.set_xlabel("Qualified training geometries")
        ax.set_ylabel(y)
        ax.set_xticks(sizes)
    fig.suptitle("Development learning curve · fill/mixed · seed 42")
    fig.savefig(report / "learning_curve.png", dpi=150)
    plt.close(fig)
    text = [
        "# Neural pressure fits and sample-coverage measurements",
        "",
        f"Domain `{domain}` used {n} qualified training geometries and {len(seal['dev_ids'])} development geometries. The final budget was {seal['updates']} AdamW updates per member. Two fixed tap slabs and the predicted outlet gauge were applied to all physical field exports. Each subsequent row averages the three independently evaluated checkpoints on the same development geometries.",
        "",
        "| Recipe | Train core relative L2 | Dev core relative L2 | Train relative drop MAE | Dev relative drop MAE | Dev core RMSE | Dev drop MAE | Dev negative-drop fraction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for recipe, g in frame.groupby("recipe", sort=True):
        vals = g.mean(numeric_only=True)
        keys = [
            "train_core_relative",
            "dev_core_relative",
            "train_drop_relative",
            "dev_drop_relative",
            "dev_core_rmse",
            "dev_drop_mae",
            "dev_negative_drop_rate",
        ]
        text.append(
            "| " + recipe + " | " + " | ".join(f"{vals[k]:.5g}" for k in keys) + " |"
        )
    text.extend(
        [
            "",
            "## Training-set size",
            "",
            "The same seed, mixed objective and number of optimizer updates were used across sizes. Smaller sets see more passes per geometry. All predictions below are rescored in the initial full training set's pressure units and amplitude strata on identical development cases. Relative pressure uses RMS restricted to active core cells. Both core RMS and absolute drop denominators use a training-only floor in these developer readouts. The reported interval describes paired variation across development geometry groups at one seed.",
            "",
            "| Qualified training geometries | Mean absolute score | Balanced relative score | Relative core L2 | Relative drop MAE |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for n in sizes:
        r = scores[n]
        text.append(
            f"| {n} | {r['absolute']:.6g} | {r['balanced']:.5g} | {r['core_rel']:.5g} | {r['drop_rel']:.5g} |"
        )
    a, b = curve["delta_balanced_ci95"]
    text.extend(
        [
            "",
            f"Between the last two sizes the ratio of macro relative scores was {curve['full_over_two_thirds_balanced']:.4f}; the paired group-bootstrap interval for the additive change was [{a:.4f}, {b:.4f}]. {curve['accepted_draws']}/5,000 group-resamples contained all observed amplitude strata. The matching absolute score ratio was {curve['full_over_two_thirds_absolute']:.4f}.",
            "",
            "![Development learning curve](learning_curve.png)",
            "",
            "[Per-member fits and both splits](fit_summary.csv) · [Selected states, memberships and scaling](selection.json) · [Per-case curve evidence]("
            + curve_file.with_suffix(".csv").name
            + ")",
            "",
            "## Optimization budget",
            "",
        ]
    )
    if domain == "g6_diagnostic":
        s = read(ROOT / "reports/g7_models/adequacy.json")["runs"]
        text.append(
            "The seed-42 fill/full-grid G6 control kept the registered initial state, AdamW, batches and original absolute checkpoint-selection rule; the cosine schedule was stretched to each horizon. The 200-epoch branch cleared the 3% improvement criterion and the 400-epoch branch exhausted the bounded extension. The subsequent mechanism panel uses its own stratified selector."
        )
        text.extend(
            [
                "",
                "| Updates | Selected epoch | Train/dev relative core L2 | Train/dev relative drop MAE | Dev absolute score |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for r in s:
            t, d = r["train"], r["dev"]
            text.append(
                f"| {r['epochs_run'] * 8} | {r['epoch']} | {t['core_relative']:.3f} / {d['core_relative']:.3f} | {t['drop_relative']:.3f} / {d['drop_relative']:.3f} | {r['dev_score']:.6g} |"
            )
    else:
        text.extend(
            [
                "| Fill/core+drop budget | Selected update | Train/dev balanced | Train/dev absolute | Wall seconds |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for m in seal["adequacy"]:
            t, d = m["metrics"]["train"], m["metrics"]["dev"]
            text.append(
                f"| {m['steps']} | {m['selected_step']} | {t['balanced']:.4f} / {d['balanced']:.4f} | {t['absolute']:.5g} / {d['absolute']:.5g} | {m['wall_seconds']:.2f} |"
            )
    text.append("")
    (report / "fits.md").write_text("\n".join(text), encoding="utf8")
    print(domain, "fits", len(frame), "training sizes", sizes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["g6_diagnostic", "native"])
    main(parser.parse_args().domain)
