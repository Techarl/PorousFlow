"""Check both scheduler receipts, summarize three paired seeds, and replay all fields on CPU."""

import argparse
import csv
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
from dual_a_deep_report import matches_windows_record, read_csv
from final_a_matched import JOB as MATCHED_JOB
from final_a_train import JOB, MODELS, ROOT, SEEDS, digest, frozen

RESULT = ROOT / "reports/final_a"
ORIGINAL = ROOT / "reports/dual_a_deep/combined"
FIELDS = ("fluid_rmse", "fluid_relative_l2", "drop_abs_error", "encoded_rmse")
ALL_SEEDS = (42, *SEEDS)


def seed_dir(seed, label=None):
    if label == "smooth_matched":
        return RESULT / str(seed)
    return ORIGINAL if seed == 42 else RESULT / str(seed)


def write_csv(filename, rows):
    with (RESULT / filename).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verified_receipt(path, job, request):
    record = json.loads(path.read_bytes())
    if (record["status"], record["exit_code"], record["job_id"]) != (
        "complete",
        0,
        job,
    ):
        raise RuntimeError(f"Missing successful scheduler receipt for {job}")
    if not matches_windows_record(request, record["request_sha256"]):
        raise ValueError(f"Unrecognized request for {job}")
    return record


def export(inbox, matched):
    job = MATCHED_JOB if matched else JOB
    prefix = "init_matched_" if matched else ""
    path = inbox / ("receipt_" + job + ".json")
    record = verified_receipt(path, job, RESULT / (prefix + "gpu_request.json"))
    products = {Path(p).resolve(): v for p, v in record["products"].items()}
    output = ROOT / "artifacts/final_a" / job
    for seed in ALL_SEEDS if matched else SEEDS:
        for model in ("smooth_matched",) if matched else MODELS:
            dest = seed_dir(seed, model)
            dest.mkdir(exist_ok=True)
            for ext in (".pt", ".csv", ".json"):
                src = output / str(seed) / (model + ext)
                if digest(src) != products[src.resolve()]["sha256"]:
                    raise ValueError(f"Scheduler output differs: {src}")
                shutil.copyfile(src, dest / src.name)
    shutil.copyfile(path, RESULT / (prefix + "gpu_receipt.json"))


def verify_fit_files(manifest, labels, prefix):
    original = verified_receipt(
        ORIGINAL / "gpu_receipt.json", frozen.JOB, ORIGINAL.parent / "gpu_request.json"
    )
    extra = verified_receipt(
        RESULT / "gpu_receipt.json", JOB, RESULT / "gpu_request.json"
    )
    matched_record = None
    expected_init = {}
    if "smooth_matched" in labels:
        matched_record = verified_receipt(
            RESULT / "init_matched_gpu_receipt.json",
            MATCHED_JOB,
            RESULT / "init_matched_gpu_request.json",
        )
        expected_init = json.loads((RESULT / "init_audit.json").read_bytes())
    valid = {
        r["group"]: r for r in manifest if r["group_split"] == "official_validation"
    }
    if len(valid) != 157:
        raise ValueError("Official validation group count changed")
    tables, receipts = {}, []
    for seed in ALL_SEEDS:
        for label in labels:
            record = (
                matched_record
                if label == "smooth_matched"
                else (original if seed == 42 else extra)
            )
            outputs = {p.replace("\\", "/"): v for p, v in record["products"].items()}
            base = seed_dir(seed, label)
            identity = {}
            for ext in (".pt", ".csv", ".json"):
                name = label + ext
                suffix = "/" + name if record is original else f"/{seed}/{name}"
                (reference,) = [v for p, v in outputs.items() if p.endswith(suffix)]
                if not matches_windows_record(base / name, reference["sha256"]):
                    raise ValueError(f"Receipt digest mismatch for {base / name}")
                identity[ext[1:] + "_sha256"] = reference["sha256"]
            stats = json.loads((base / (label + ".json")).read_bytes())
            if (
                stats["checkpoint_sha256"] != identity["pt_sha256"]
                or stats["steps"] != 1640
            ):
                raise ValueError("Unexpected checkpoint or training step count")
            if label == "smooth_matched":
                anchor = expected_init[str(seed)]
                if (
                    stats["initial_state_sha256"] != anchor["warm_combined_init_sha256"]
                    or stats["loader_generator_initial_state_sha256"]
                    != anchor["loader_generator_initial_state_sha256"]
                ):
                    raise ValueError("Warm initialization or loader state differs")
            if stats["train_rows"] != (1311 if label == "combined_fill" else 798):
                raise ValueError("Unexpected training count")
            rows = read_csv(base / (label + ".csv"))
            by_group = {r["group"]: r for r in rows}
            if len(rows) != 157 or by_group.keys() != valid.keys():
                raise ValueError("Incomplete or duplicated evaluation rows")
            for group, row in by_group.items():
                ref = valid[group]
                if row["domain"] != ref["domain"] or row["row"] != ref["row"]:
                    raise ValueError("Mismatched validation identities")
                if not np.isfinite([float(row[k]) for k in FIELDS]).all():
                    raise ArithmeticError("Nonfinite scores")
            tables[seed, label] = by_group
            receipts.append(
                dict(
                    seed=seed,
                    model=label,
                    train_rows=stats["train_rows"],
                    steps=stats["steps"],
                    lr=stats["lr"],
                    seconds=stats["seconds"],
                    parameters=stats["parameters"],
                    **identity,
                )
            )
    write_csv(prefix + "fits.csv", receipts)
    return valid, tables


def summarize(valid, tables, labels, prefix):
    summaries, changes, intervals, by_geometry = [], [], [], []
    for domain in ("smooth", "rough"):
        groups = sorted(g for g, r in valid.items() if r["domain"] == domain)
        # Arrays are aligned by geometry identity across all six fits.
        rng = np.random.default_rng(42)
        draws = rng.integers(len(groups), size=(4000, len(groups)))
        arrays = {}
        for label in labels:
            for metric in FIELDS:
                arrays[label, metric] = np.array(
                    [
                        [float(tables[s, label][g][metric]) for g in groups]
                        for s in ALL_SEEDS
                    ]
                )
            for i, seed in enumerate(ALL_SEEDS):
                metrics = {k + "_mean": arrays[label, k][i].mean() for k in FIELDS}
                summaries.append(
                    dict(
                        seed=seed, domain=domain, model=label, n=len(groups), **metrics
                    )
                )
            for j, group in enumerate(groups):
                metrics = {
                    k + "_seed_mean": arrays[label, k][:, j].mean() for k in FIELDS
                }
                by_geometry.append(
                    dict(
                        group=group,
                        row=valid[group]["row"],
                        domain=domain,
                        model=label,
                        **metrics,
                    )
                )
        for metric in FIELDS:
            a, b = (arrays[label, metric] for label in labels)
            for seed, reference, candidate in zip(
                (*ALL_SEEDS, "three_seed_mean"),
                [*a, a.mean(axis=0)],
                [*b, b.mean(axis=0)],
                strict=True,
            ):
                delta = candidate - reference
                boot = delta[draws].mean(axis=1)
                low, high = np.quantile(boot, [0.025, 0.975])
                relative_low, relative_high = np.quantile(
                    -100 * boot / reference[draws].mean(axis=1), [0.025, 0.975]
                )
                changes.append(
                    {
                        "seed": seed,
                        "domain": domain,
                        "metric": metric,
                        "smooth_only": reference.mean(),
                        "combined": candidate.mean(),
                        "difference": delta.mean(),
                        "reduction_percent": -100 * delta.mean() / reference.mean(),
                        "group_bootstrap_diff_lo": low,
                        "group_bootstrap_diff_hi": high,
                        "group_bootstrap_reduction_percent_lo": relative_low,
                        "group_bootstrap_reduction_percent_hi": relative_high,
                    }
                )
            delta_seed = (b - a).mean(axis=1)
            percent_seed = -100 * delta_seed / a.mean(axis=1)
            intervals.append(
                {
                    "domain": domain,
                    "metric": metric,
                    "seeds": 3,
                    "diff_seed_mean": delta_seed.mean(),
                    "diff_seed_sd": delta_seed.std(ddof=1),
                    "diff_seed_min": delta_seed.min(),
                    "diff_seed_max": delta_seed.max(),
                    "reduction_percent_seed_mean": percent_seed.mean(),
                    "reduction_percent_seed_min": percent_seed.min(),
                    "reduction_percent_seed_max": percent_seed.max(),
                }
            )
    write_csv(prefix + "seed_metrics.csv", summaries)
    write_csv(prefix + "paired_changes.csv", changes)
    write_csv(prefix + "seed_variability.csv", intervals)
    write_csv(prefix + "validation_groups.csv", by_geometry)


def replay(data, upstream, valid, tables, labels, prefix):
    if frozen.revision(upstream) != frozen.REV:
        raise ValueError("Unexpected upstream model version")
    sys.path.insert(0, str(upstream / "permFNO"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = json.loads((ORIGINAL / "inputs.json").read_bytes())
    maxima = []
    with ExitStack() as stack:
        files = {}
        for name in {r["file"] for r in valid.values()}:
            p = data / name
            if digest(p) != config["sources"][name]:
                raise ValueError(f"Different validation input: {name}")
            files[name] = stack.enter_context(h5py.File(p))
        dataset = frozen.Fields(list(valid.values()), files, False)
        for seed in ALL_SEEDS:
            for label in labels:
                state = torch.load(
                    seed_dir(seed, label) / (label + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
                if (
                    state["seed"] != seed
                    or state["with_sdf"]
                    or state["scale"] != frozen.PRESSURE_SCALE
                ):
                    raise ValueError("Unexpected checkpoint metadata")
                model = frozen.make_model("fno").eval()
                model.load_state_dict(state["model"])
                t0 = perf_counter()
                results = frozen.evaluate(model, dataset, "cpu")
                elapsed = perf_counter() - t0
                for domain in ("smooth", "rough"):
                    rows = [r for r in results if r["domain"] == domain]
                    old = tables[seed, label]
                    max_error = {}
                    for metric in FIELDS:
                        cpu = np.array([r[metric] for r in rows])
                        gpu = np.array([float(old[r["group"]][metric]) for r in rows])
                        if not np.allclose(cpu, gpu, rtol=1e-3, atol=1e-7):
                            raise ArithmeticError(
                                f"Cross-device discrepancy: {seed} {label} {domain} {metric}"
                            )
                        max_error["max_abs_" + metric] = np.abs(cpu - gpu).max()
                    maxima.append(
                        dict(
                            seed=seed,
                            model=label,
                            domain=domain,
                            checked_rows=len(rows),
                            full_validation_wall_s=elapsed,
                            **max_error,
                        )
                    )
                print("Replayed", seed, label, flush=True)
    write_csv(prefix + "cpu_replay.csv", maxima)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "repo/data/raw")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument("--export-inbox", type=Path)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Report matched starts and reuse the original combined fits",
    )
    args = parser.parse_args()
    labels = ("smooth_matched", "combined_fill") if args.matched else MODELS
    prefix = "init_matched_" if args.matched else ""
    if args.export_inbox:
        export(args.export_inbox, args.matched)
    manifest = ROOT / "reports/dual_a_cpu/manifest.csv"
    original = json.loads((ORIGINAL / "inputs.json").read_bytes())
    if not matches_windows_record(manifest, original["manifest_sha256"]):
        raise ValueError("Changed split manifest")
    valid, tables = verify_fit_files(read_csv(manifest), labels, prefix)
    summarize(valid, tables, labels, prefix)
    if not args.skip_cpu:
        replay(
            args.data,
            args.upstream,
            valid,
            tables,
            ("smooth_matched",) if args.matched else labels,
            prefix,
        )


if __name__ == "__main__":
    main()
