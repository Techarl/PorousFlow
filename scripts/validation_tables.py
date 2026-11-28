"""Render the frozen scientific validation index into tables and per-seed loss curves."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"


def load(run):
    return json.loads((REPORT / "runs" / f"{run}.json").read_text())


def table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join(
        [line(header), line(["---"] * len(header)), *(line(row) for row in rows)]
    )


def stat(values, n=5):
    return f"{np.mean(values):.{n}f} ± {np.std(values, ddof=1):.{n}f}"


def report(path, sections):
    dest = REPORT / path
    # Keep scientific interpretation only when it describes these exact run IDs.
    signature = hashlib.sha256(
        (REPORT / "sprint3_index.json").read_text(encoding="utf-8").encode()
    ).hexdigest()
    marker = f"<!-- Review for {signature} -->"
    if dest.exists():
        previous = dest.read_text(encoding="utf-8")
        if marker in previous:
            note, end, _ = previous.partition(marker)[2].partition(
                "<!-- End review -->"
            )
            if end:
                sections.insert(1, marker + note + end)
    dest.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def repeated(index):
    evaluation = load(index["analysis"]["official_evaluation"])
    rows, budgets, repeated = [], [], {}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained", sharex=True)
    for result in evaluation["results"]:
        run = result["artifact_dir"]
        member = result["member"]
        protocol, seed = member.split("-")
        cfg = load(run)
        hist = cfg["histories"][member][1:]
        best = min(hist, key=lambda r: r["weighted_mse"])
        final = hist[-1]
        key = "C8" if protocol == "C" and cfg["config"]["modes"] == [8, 8] else protocol
        repeated.setdefault(key, []).append(final)
        name = {
            "C": "Standard FNO-C",
            "U": "U-Net",
            "M": "Matched U-Net + xy",
            "C8": "Compact FNO-C",
            "X": "U-Net + xy",
        }[key]
        rows.append(
            [
                name,
                seed,
                best["epoch"],
                f"{best['train_weighted_mse']:.6f}",
                f"{best['weighted_mse']:.6f}",
                f"{best['rmse']:.5f}",
                f"{final['train_weighted_mse']:.6f}",
                f"{final['weighted_mse']:.6f}",
                f"{final['rmse']:.5f}",
                f"{final['mae']:.5f}",
                f"{final['rel_l2']:.5f}",
            ]
        )
        params = int(
            (ROOT / "artifacts" / run / member / "model.txt")
            .read_text()
            .rsplit("parameters=", 1)[1]
        )
        budgets.append(
            [
                name,
                seed,
                f"{params:,}",
                f"{result['rmse']:.5f}",
                f"{result['inlet_r2']:.4f}",
                f"{result['cuda_inference_ms']:.2f}",
                f"{result['inference_state_bytes'] / 2**20:.2f}",
                f"{max(r['peak_allocated'] for r in hist) / 2**20:.1f}",
                f"{max(r['peak_reserved'] for r in hist) / 2**20:.1f}",
                f"{sum(r['seconds'] for r in hist) / 60:.2f}",
            ]
        )
        j = {"C": 0, "U": 1}.get(key, 2)
        for i, m in enumerate(("train_weighted_mse", "weighted_mse")):
            ax = axes[i, j]
            ax.semilogy(
                [r["epoch"] for r in hist],
                [r[m] for r in hist],
                label=seed if j < 2 else name,
            )
            title = name if j < 2 else "Capacity controls"
            ax.set_title(title + " / " + ("training" if i == 0 else "validation"))
            ax.set(xlabel="Epoch", ylabel="Encoded weighted MSE")
            ax.legend(title="Seed" if j < 2 else "Seed 42", loc="upper right")
    fig.savefig(REPORT / "figures/sprint3_training.png", dpi=150)
    plt.close(fig)
    summary = []
    for key, name in (("C", "Standard FNO-C"), ("U", "U-Net")):
        summary.append(
            [
                name,
                *[
                    stat([r[k] for r in repeated[key]])
                    for k in ("rmse", "mae", "rel_l2", "weighted_mse")
                ],
            ]
        )
    report(
        "repeated_seed_summary.md",
        [
            "# Seed stability and model capacity",
            "All official runs fit the same 798 Smooth rows for 50 epochs (10,000 AdamW updates), using the same ordered samples within a seed, scalar pressure target, spatial weights, FP32, clipping and two-epoch warm-up/cosine schedule. Seed 42 for the standard models was archived in Sprint 2. Seeds 43 and 44 are new. The modes argument stored for the U-Net repeat is ignored by its constructor. The 100 official validation rows were monitored every epoch and used to select best weights.",
            "## Official validation across initialization and shuffle seeds",
            "Arithmetic mean ± sample SD (three model seeds). RMSE pools all encoded field pixels per seed. Relative L2 averages normalized errors per geometry. The same 100 validation rows appear in every trial.",
            table(
                ["Model", "Field RMSE", "Field MAE", "Relative L2", "Weighted MSE"],
                summary,
            ),
            "## Best and final checkpoints",
            "Best minimizes encoded weighted validation MSE. Train loss is accumulated over the updates in that epoch. Final uses epoch 50 for every predictor.",
            table(
                [
                    "Model",
                    "Seed",
                    "Best epoch",
                    "Best train MSE",
                    "Best val MSE",
                    "Best RMSE",
                    "Final train MSE",
                    "Final val MSE",
                    "Final RMSE",
                    "Final MAE",
                    "Final rel. L2",
                ],
                rows,
            ),
            "![Training and validation loss for each seed](figures/sprint3_training.png)",
            "## Accuracy and computational cost",
            "On one RTX 3070 Ti Laptop GPU, latency is synchronized, batch one, averaged over 100 forward passes after ten warm-ups; inputs already reside on the device. State size includes serialized inference weights and buffers. VRAM is the PyTorch allocator high-water mark. Training minutes sum epoch timers including validation, excluding checkpoint serialization, setup and final export.",
            table(
                [
                    "Model",
                    "Seed",
                    "Parameters",
                    "RMSE",
                    "Inlet R²",
                    "ms/input",
                    "State MiB",
                    "Allocated MiB",
                    "Reserved MiB",
                    "Epoch minutes",
                ],
                budgets,
            ),
            "The six-level matched U-Net uses widths 16, 32, 64, 128, 256, 512 and a 1,408-channel bottleneck on a 5 × 4 grid. Width was chosen solely by parameter count. It receives normalized x and y on the same grid as the FNO. U-Net + xy changes only the small U-Net input. The compact FNO retains two width-32 layers but uses 8 × 8 modes instead of 80 × 64. The three additional controls each use seed 42. Width, receptive field, Fourier truncation and optimizer response can still affect the comparison.",
            "[Run index and checkpoints](sprint3_index.json) · [Metric reconciliation](../research/metric_reconciliation.md)",
        ],
    )


def groups(index):
    diagnostics = index["analysis"]
    group_rows, signal_rows, summary, mapping = [], [], [], {}
    quantiles = []
    memberships = []
    for split in ("official", 4401, 4402, 4403):
        if split != "official":
            suffix = "" if split == 4401 else "_" + str(split)
            manifest = json.loads(
                (ROOT / f"data/metadata/smooth_group_split{suffix}.json").read_text()
            )
            memberships.append(set(manifest["heldout_rows"]))
        for key in ("C", "U"):
            run = load(diagnostics[f"{split}-{key}"])
            for pop, s in run["stats"].items():
                indiv = list(s["member_rmse"].values())
                grouping = (key, pop, split == "official")
                mapping.setdefault(grouping, []).append(np.mean(indiv))
                group_rows.append(
                    [
                        split,
                        key,
                        pop,
                        s["n"],
                        *[f"{v:.5f}" for v in indiv],
                        f"{np.std(indiv, ddof=1):.5f}",
                        f"{s['ensemble_rmse']:.5f}",
                        f"{s['ensemble_mae']:.5f}",
                        f"{s['relative_l2']:.5f}",
                    ]
                )
                quantiles.append(
                    [split, key, pop, *[f"{x:.4f}" for x in s["error_quantiles"]]]
                )
                for score, res in s["signals"].items():
                    signal_rows.append(
                        [
                            split,
                            key,
                            pop,
                            score,
                            f"{res['rho']:.3f}"
                            if res["rho"] is not None
                            else "undefined",
                            f"{res['hits']}/{res['events']}",
                            f"{res['precision']:.2f}",
                            f"{res['recall']:.2f}",
                        ]
                    )
    for (key, pop, full), v in mapping.items():
        if not full:
            summary.append([key, pop, stat(v)])
    overlaps = [
        len(memberships[a] & memberships[b]) for a, b in ((0, 1), (0, 2), (1, 2))
    ]
    report(
        "generalization_study.md",
        [
            "# Repeated Smooth geometry holdout",
            "Three deterministic permutations of 796 observed geometry groups within smooth_train_2D.h5 each withheld 100 groups. Groups use transitive closure over numerical ID and exact dihedral matches on full fill, cropped fill or thresholded cropped fill. Rows 445/552 (ID 188) and 467/479 (IDs 632/631) stay together. The pairwise held-out row overlaps for 4401/4402, 4401/4403 and 4402/4403 were "
            + ", ".join(map(str, overlaps))
            + ". IDs and raster hashes can miss perturbed relatives, and source-image lineage across families is unknown.",
            "Each five-epoch trial uses model seeds 42 and 43, batch two, AdamW at 0.001 and the same sample order within a split and seed. C uses 8 × 8 modes. The official full-training reference uses more rows and therefore more updates per epoch. ‘Official’ as a population always identifies the separate 100-row validation file.",
            "## Variation across the three split seeds",
            "First average the two individual-model RMSEs within a split. Then take the mean and sample SD over the three split means. The shared official rows and overlapping holdouts limit independence.",
            table(["Model", "Evaluation population", "RMSE across splits"], summary),
            "## Scores by fit, population and model seed",
            "Within-fit SD varies model seed alone. Ensemble metrics score the mean of two predicted fields. Their RMSE can differ from the mean of the individual-model RMSEs.",
            table(
                [
                    "Fit split",
                    "Model",
                    "Population",
                    "Rows",
                    "RMSE 42",
                    "RMSE 43",
                    "Within-fit SD",
                    "Ensemble RMSE",
                    "Ensemble MAE",
                    "Ensemble rel. L2",
                ],
                group_rows,
            ),
            "[Per-row distributions and signal tests](reliability_study.md) · [Exact run mapping](sprint3_index.json)",
        ],
    )
    report(
        "reliability_study.md",
        [
            "# Reliability across Smooth populations",
            "Each pair of independently seeded networks predicts an ensemble mean. Error is its per-row relative L2 on the encoded field. Disagreement is the spatial RMS of the two predictions’ population SD. Descriptor NN is Euclidean distance to the closest training geometry in 18 training-standardized coordinates (4 × 4 local solid fractions and two mean directional interface differences). Descriptor centroid is standardized distance to the training mean. Pooled NN uses RMS distance to the nearest training 16 × 16 core fill map. All descriptor transformations fit only training inputs.",
            "For each population separately, rank exactly ceil(n/10) rows by descending score and compare with the same number ranked by true error. Ties follow row order. Precision and recall coincide by construction. Random ranking has expected precision k/n. These retrospective comparisons measure ranking only. No operating threshold, failure probability or out-of-family alarm has been validated.",
            table(
                [
                    "Fit split",
                    "Model",
                    "Population",
                    "Score",
                    "Spearman ρ",
                    "Hits/events",
                    "Precision",
                    "Recall",
                ],
                signal_rows,
            ),
            "## Per-row relative L2 quantiles of the ensemble",
            table(
                ["Fit split", "Model", "Population", "P10", "Median", "P90", "Max"],
                quantiles,
            ),
            "Per-row Parquet files are archived beside each diagnostic JSON. [Source runs](sprint3_index.json)",
        ],
    )


def acquisition(index):
    rows, diagnostics, by_method = [], [], {}
    for seed in (901, 902, 903):
        run = "acquisition-7db2c90c7e" if seed == 901 else index["jobs"][f"pool-{seed}"]
        trial = load(run)
        for method, rounds in trial["results"].items():
            for step in rounds:
                budget = len(step["rows"])
                score = step["scores"]
                by_method.setdefault((method, budget), []).append(score["rmse"])
                rows.append(
                    [
                        seed,
                        method,
                        budget,
                        f"{score['rmse']:.5f}",
                        f"{score['mae']:.5f}",
                        f"{score['rel_l2']:.5f}",
                        f"{step['seconds']:.1f}",
                        f"{step['peak_allocated_bytes'] / 2**20:.1f}",
                    ]
                )
        diag = load(index["analysis"][f"pool-{seed}"])
        for stage in diag["rounds"]:
            diagnostics.append(
                [
                    seed,
                    stage["strategy"],
                    stage["starting_budget"],
                    f"{stage['score_vs_rel_l2']['rho']:.3f}",
                    f"{stage['score_vs_mse']['rho']:.3f}",
                    f"{stage['selected_relative_l2']:.3f}",
                    f"{stage['candidate_relative_l2']:.3f}",
                    f"{stage['selected_nn']:.2f}",
                    f"{stage['candidate_nn']:.2f}",
                ]
            )
    summary = [
        [method, *[stat(by_method[(method, b)]) for b in (32, 64, 96)]]
        for method in ("random", "uncertainty", "diversity")
    ]
    report(
        "active_learning_study.md",
        [
            "# Offline acquisition across three pools",
            "Pool seeds 901, 902 and 903 sample 256 training rows from distinct observed groups. The first 32 labels and their model are shared by all three strategies in each pool. Acquisition adds 32 labels twice. Random selection retains RNG seed 902 across pools. Each fit starts fresh from model seeds 42 and 43, with five epochs per member. Validation uses the same 100 official Smooth rows and never enters selection. All strategies, training budgets, acquisition rules and evaluation targets were frozen before the pool repeats.",
            "## Official encoded field RMSE",
            "Mean ± sample SD over the three pool seeds. Increasing label count also increases the number of updates at fixed epochs.",
            table(["Strategy", "32 labels", "64 labels", "96 labels"], summary),
            table(
                [
                    "Pool",
                    "Strategy",
                    "Labels",
                    "RMSE",
                    "MAE",
                    "Relative L2",
                    "Fit + validation seconds",
                    "Allocated MiB",
                ],
                rows,
            ),
            "## What disagreement selected",
            "After freezing all selections, score the archived two-model ensemble on all remaining candidates at each stage using their existing labels. Spearman coefficients compare disagreement with relative L2 and per-image MSE. Selected and candidate means compare error and distance to the nearest labeled geometry. Distance uses the same pool-standardized descriptors as diversity acquisition. Each 32-label stage shares one ensemble and candidate set. At 64 labels both now differ by strategy. The original disagreement top-32 selection is checked against the archived acquisition rows.",
            table(
                [
                    "Pool",
                    "Strategy",
                    "Start labels",
                    "ρ rel. L2",
                    "ρ MSE",
                    "Selected rel. L2",
                    "Pool rel. L2",
                    "Selected distance",
                    "Pool distance",
                ],
                diagnostics,
            ),
            "A model mismatch can rank errors poorly. Even accurate error ranking need not produce informative training examples after retraining. These experiments measure only offline predictions at fixed budgets. No intervention isolated a causal mechanism or measured saved CFD solves. [Frozen runs and per-candidate data](sprint3_index.json)",
        ],
    )


if __name__ == "__main__":
    index = json.loads((REPORT / "sprint3_index.json").read_text())
    repeated(index)
    groups(index)
    acquisition(index)
