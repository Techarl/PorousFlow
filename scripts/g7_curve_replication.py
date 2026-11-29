"""Repeat the frozen native training prefixes at three seeds on development geometries."""

import argparse
import json
from contextlib import nullcontext

import matplotlib

matplotlib.use("Agg")
import itertools

import pandas as pd
import torch
from g6_models import ROOT, json_save, text_sha
from g7_gpu import gpu_job
from g7_learning_curve import evaluate_curve, paired_intervals, score
from g7_native_training import fit, summarize
from g7_training_data import compact, locations, read
from matplotlib import pyplot as plt


def document(p):
    return json.loads(p.read_bytes())


def reproduce(from_cache=False):
    run, report, base = locations("native")
    selection = report / "selection.json"
    seal = document(selection)
    final = ROOT / seal["split_path"]
    if (
        final.name != "g7_split_expanded_024.json"
        or text_sha(final) != seal["split_sha256"]
    ):
        raise ValueError("The approved 24-group extension must be the final enrollment")
    enrolled = document(report / "expansion_members.json")
    if enrolled["trigger"] or enrolled["expanded_split_sha"] != seal["split_sha256"]:
        raise ValueError("The enrollment decision must be closed before replication")
    tr, dv = [read("native", {role}, split_path=base) for role in ("train", "dev")]
    full_dev_ids = [r["sample_id"] for r in dv.records]
    if full_dev_ids != seal["dev_ids"]:
        raise ValueError("The final panel changed the development population")
    sizes = document(base)["nested_train_sizes"]
    subsets = [
        compact(tr, [i for i, r in enumerate(tr.records) if r["prefix_rank"] <= n])
        for n in sizes
    ]
    if [len(s.records) for s in subsets] != [26, 58, 90] or len(
        seal["train_ids"]
    ) != 111:
        raise ValueError("The preregistered qualified prefix sizes have changed")
    rows, members = [], []
    for seed in (42, 43, 44):
        end = next(
            m
            for m in seal["members"]
            if m["recipe"] == "fill_mixed" and m["seed"] == seed
        )
        prefix = list(seal["learning_curve"]) if seed == 42 else []
        if seed != 42:
            for subset in subsets:
                name = f"replication-{len(subset.records)}-fill_mixed-{seed}-{seal['updates']}"
                if from_cache and not (run / "runs" / name / "finished.json").is_file():
                    raise ValueError(
                        "CPU-only report generation requires all enrolled fits"
                    )
                decision = report / "reference_sensitivity_decision.json"
                refits = report.parent / "reference_sensitivity/selection.json"
                if (
                    decision.is_file()
                    and document(decision)["trigger"]
                    and not refits.is_file()
                ):
                    print(
                        "Released the GPU for triggered reference fits. Rerun after their seal to reuse completed prefixes.",
                        flush=True,
                    )
                    return
                if (ROOT / "reports/g7_confirmation_lock.json").is_file() and not (
                    report / "evaluation.json"
                ).is_file():
                    print(
                        "Released the GPU for sealed prediction exports. Rerun after export to resume the same development fits.",
                        flush=True,
                    )
                    return
                prefix.append(
                    fit(
                        subset,
                        dv,
                        "fill_mixed",
                        seed,
                        seal["updates"],
                        base,
                        "replication",
                    )
                )
        group = [*prefix, end]
        if len({m["initial_sha256"] for m in group}) != 1:
            raise ValueError("Initial weights differ across sizes")
        for sub, m in zip(subsets, prefix, strict=True):
            ck = ROOT / m["checkpoint"]
            contract = document(ck.with_name("contract.json"))
            if contract["train"] != {
                r["sample_id"]: r["fields_sha256"] for r in sub.records
            } or contract["dev"] != {
                r["sample_id"]: r["fields_sha256"] for r in dv.records
            }:
                raise ValueError("A fitting prefix or development label has changed")
        values, scales = evaluate_curve("native", group, tr, dv)
        rows.append(values)
        members.extend(map(summarize, group))
    dest = report / "curve_replication"
    dest.mkdir(parents=True, exist_ok=True)
    observations = pd.concat(rows, ignore_index=True)
    observations.to_csv(dest / "per_case.csv", index=False)
    scores = pd.DataFrame(
        [
            dict(seed=seed, n_train=n, **score(v))
            for (seed, n), v in observations.groupby(["seed", "n_train"])
        ]
    )
    scores.to_csv(dest / "scores_by_seed.csv", index=False)
    # The response strata and scale are fixed for each development geometry at every size and seed.
    average = observations.groupby(
        ["sample_id", "group_id", "amplitude_bin", "n_train"], as_index=False
    )[["core_rmse", "drop_abs", "core_rel", "drop_rel"]].mean()
    counts = sorted(average.n_train.unique())
    deltas = []
    for first, second in itertools.pairwise(counts):
        pair = average[average.n_train.isin([first, second])]
        uncertainty = paired_intervals(pair)
        study = scores.set_index(["n_train", "seed"])
        for metric in ("absolute", "balanced"):
            change = study.xs(second)[metric] - study.xs(first)[metric]
            low, high = uncertainty[f"delta_{metric}_ci95"]
            deltas.append(
                {
                    "n_from": first,
                    "n_to": second,
                    "metric": metric,
                    "delta_seed42": change[42],
                    "delta_seed43": change[43],
                    "delta_seed44": change[44],
                    "observed_seeds_improved": int((change < 0).sum()),
                    "mean_delta": change.mean(),
                    "min_seed_delta": change.min(),
                    "max_seed_delta": change.max(),
                    "group_low95": low,
                    "group_high95": high,
                    "accepted_draws": uncertainty["accepted_draws"],
                }
            )
    pd.DataFrame(deltas).to_csv(dest / "paired_changes.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), constrained_layout=True)
    for ax, metric, label in zip(
        axes,
        ("absolute", "balanced"),
        ("Core RMSE + drop MAE", "Balanced relative error"),
        strict=True,
    ):
        for (seed, g), color in zip(
            scores.groupby("seed"), ("#12796d", "#b24e27", "#30559f"), strict=True
        ):
            ax.plot(g.n_train, g[metric], marker="o", color=color, label=f"seed {seed}")
        ax.set_xticks(counts)
        ax.set_xlabel("Qualified training groups")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Development training-size replication · fill/mixed")
    fig.savefig(dest / "curves.png", dpi=160)
    plt.close(fig)
    lines = [
        "# Native development learning curves across seeds",
        "",
        "At each size, the three fill/mixed fits used 3,200 updates and evaluated the same 22 development geometries. The pressure floor and amplitude strata for this comparison come from the original 90 qualified training groups. Smaller prefixes therefore have more optimizer passes per group.",
        "",
        "| Training groups | Balanced, seed 42 | Balanced, seed 43 | Balanced, seed 44 | Mean absolute score |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n, members_at_size in scores.groupby("n_train"):
        by_seed = members_at_size.set_index("seed").balanced
        lines.append(
            f"| {n} | {by_seed[42]:.4g} | {by_seed[43]:.4g} | {by_seed[44]:.4g} | {members_at_size.absolute.mean():.5g} |"
        )
    lines.extend(
        [
            "",
            "| Training groups | Score | Seeds improved | Mean paired change | Range across three seeds | Paired development group 95% interval |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in deltas:
        lines.append(
            f"| {row['n_from']} → {row['n_to']} | {row['metric']} | {row['observed_seeds_improved']}/3 | {row['mean_delta']:.5g} | [{row['min_seed_delta']:.5g}, {row['max_seed_delta']:.5g}] | [{row['group_low95']:.5g}, {row['group_high95']:.5g}] |"
        )
    lines.extend(
        [
            "",
            "Negative changes mean lower error. For the group interval, matched per-geometry errors are averaged over the three seeds before resampling entire development groups. The seed range describes the three observed optimizations. Enrollment closed under the original seed-42 rule before these descriptive repetitions.",
            "",
            "![Three-seed learning curves](curves.png)",
            "",
            "[All scored cases](per_case.csv) · [Scores by seed](scores_by_seed.csv) · [Paired changes and accepted draws](paired_changes.csv) · [Checkpoints and provenance](fit.json)",
            "",
        ]
    )
    (dest / "report.md").write_text("\n".join(lines), encoding="utf8")
    json_save(
        dest / "fit.json",
        {
            "members": members,
            "selection_sha256": text_sha(selection),
            "base_split_sha256": text_sha(base),
            "final_split_sha256": text_sha(final),
            "protocol_sha256": text_sha(ROOT / "research/g7_curve_replication.md"),
            "code_sha256": {
                name: text_sha(ROOT / "scripts" / name)
                for name in ("g7_curve_replication.py", "g7_learning_curve.py")
            },
            "reference_scales": scales,
            "dev_ids": full_dev_ids,
            "test_fields_opened": 0,
            "scope": "Development-only estimate of training-size variability at fixed enrollment and recipe.",
        },
    )
    print(pd.DataFrame(deltas).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--from-cache",
        action="store_true",
        help="Recompute development tables on CPU from all six completed extra fits",
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    with nullcontext() if args.from_cache else gpu_job("native-curve-replications"):
        reproduce(args.from_cache)
