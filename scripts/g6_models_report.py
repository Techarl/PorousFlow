"""Summarize model fitting and development diagnostics from immutable measured results."""

import json

import numpy as np
import pandas as pd
from g6_models import REPORT, RUNS, json_save
from scipy.stats import spearmanr


def load(name):
    return json.loads((REPORT / name).read_bytes())


def main():
    seal = load("selection.json")
    modes = load("train_pressure_modes.json")
    contract = load("train_contract.json")
    logs = sorted((RUNS / "gpu_jobs").glob("*.json"))
    if logs:
        attempts = [json.loads(p.read_bytes()) for p in logs]
        if any(a["status"] == "running" for a in attempts):
            raise ValueError("A GPU job is still open")
        json_save(
            REPORT / "worker_cost.json",
            {
                "scope": "Serial model train/evaluate worker wall time, including label verification and I/O within the workers.",
                "total_seconds": sum(a["wall_seconds"] for a in attempts),
                "attempts": attempts,
            },
        )
    cost = load("worker_cost.json")
    scores = pd.read_parquet(REPORT / "rows.parquet")
    dev = scores[scores["split"] == "dev"]
    latency = pd.read_csv(REPORT / "inference_cost.csv")
    output = [
        "# Unified pressure model fitting and development measurements",
        "",
        f"The selection seal covers {len(seal['members'])} predictors fit on {len(contract['data']['train'])} qualified training geometries and selected on {len(contract['data']['dev'])} development geometries. All FNO pairs at a given seed started from exactly the same parameter bytes. The full checkpoints, fit data contract, selection history and timing definitions are linked below.",
        "",
        "## CNN learning-rate screening",
        "",
        "| Learning rate | Chosen epoch / 35 | Dev score (lattice pressure) | GPU job wall time (s) |",
        "|---:|---:|---:|---:|",
    ]
    for row in seal["screening_runs"]:
        output.append(
            f"| {row['lr']} | {row['epoch']} | {row['dev_score']:.6g} | {row['seconds']:.2f} |"
        )
    output.extend(
        [
            "",
            f"The final CNN uses learning rate {seal['cnn_chosen_lr']}. The score sums average per-geometry active core RMSE and tap-drop MAE. Each is in the same pressure units.",
            "",
            "## Final fits",
            "",
            "| Variant | Seed | Selected epoch | Fit wall time (s) | Parameters / stored coefficients | GPU inference (ms) | Dev predicted/true drop SD | Dev drop Spearman ρ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in seal["members"]:
        key, seed = m["model"], m["seed"]
        d = dev[(dev["model"] == key) & (dev["seed"] == seed)]
        std = d["drop_pred"].std() / d["drop_true"].std()
        corr = (
            spearmanr(d["drop_pred"], d["drop_true"]).statistic
            if d["drop_pred"].nunique() > 1
            else np.nan
        )
        l = latency[(latency.model == key) & (latency.seed == seed)].iloc[0]
        output.append(
            f"| {key} | {seed} | {m.get('epoch', '—')} | {m['seconds']:.2f} | {m['parameters']:,} | {l.single_forward_and_drop_ms:.4f} | {std:.4f} | {corr:.3f} |"
        )
    output.extend(
        [
            "",
            "Geometry-only variation in the development predictions checks for collapse to a constant. A high variation ratio alone does not establish accurate drops. Neural fits used one GPU. Ridge and low-rank fits used CPU. All inference entries used the same GPU, synchronized protocol and precomputed features.",
            "",
            "## Pressure amplitude and residual shape",
            "",
            f"The observed-fluid fits use the {modes['train']['active_observations']:,} active core observations in training; {modes['train']['core_sites_common_to_all']} core sites are active in every training geometry. Missing cells carry zero statistical weight. Centering and rank-k bases use training data. True drops define the linear trend between the two fixed taps. The detrended development projection and the fitted coefficients below use observed development labels and are oracle diagnostics.",
            "",
            "| Target | Training observed variance explained, ranks 1 / 2 / 4 / 8 | Rank-1 absolute Spearman with train drop | Rank-8 dev oracle pressure RMSE |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in ("fluid", "detrended"):
        table = modes[key]["ranks"]
        pct = " / ".join(
            f"{100 * table[str(k)]['training_explained_observed_variance']:.2f}%"
            for k in (1, 2, 4, 8)
        )
        output.append(
            f"| {key} | {pct} | {table['1']['mode1_train_drop']['abs_spearman']:.4f} | {table['8']['dev_observed_oracle_rmse']:.6g} |"
        )
    unmodeled = (
        modes["detrended"]["centered_energy_per_observed_pixel"]
        / modes["fluid"]["centered_energy_per_observed_pixel"]
    )
    output.extend(
        [
            "",
            f"The detrended centered energy is {100 * unmodeled:.2f}% of the centered fluid pressure energy on the same training observations. Because the line is fixed by the two taps, it can underfit or overcorrect local shape. These variance results describe label structure; the low-rank predictor in the table above infers coefficients from geometry.",
            "",
            "The full numerical arrays and run contracts are in [pressure modes](train_pressure_modes.json), [selection and epoch traces](selection.json), [training references](train_contract.json), [evaluation receipt](evaluation.json) and [inference timing](inference_cost.csv). [Input, objective and inference definitions](../../research/g6_model_comparison.md).",
            "",
            "Regenerate this report after evaluation with `python scripts/g6_models_modes.py` followed by `python scripts/g6_models_report.py`.",
        ]
    )
    output.extend(
        [
            "",
            f"The [GPU stage meter](worker_cost.json) recorded {cost['total_seconds']:.2f} wall seconds across {len(cost['attempts'])} train/evaluation attempts including setup within these workers.",
        ]
    )
    (REPORT / "fitting.md").write_text("\n".join(output) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
