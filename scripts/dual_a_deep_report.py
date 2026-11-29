"""Verify shared-scheduler results, package the trained models and replay selected rows on CPU."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch
from decoder_trial import REV, ROOT, revision
from dual_a_deep_eval import digest
from dual_a_deep_train import JOB, Fields, evaluate, make_model

MODELS = ("smooth_fill", "combined_fill", "combined_fill_sdf", "combined_unet")
COLS = ("fluid_rmse", "fluid_relative_l2", "drop_abs_error", "encoded_rmse")
DEST = ROOT / "reports/dual_a_deep/combined"


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def matches_windows_record(path, expected):
    if digest(path) == expected:
        return True
    if path.suffix not in {".csv", ".json"}:
        return False
    # Git may check the Windows-generated text artifacts out with LF on other hosts.
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest() == expected


def compare_groups():
    """Resample the observed validation groups; training seed stays fixed."""
    rng = np.random.default_rng(42)
    tables = {name: read_csv(DEST / (name + ".csv")) for name in MODELS}
    comparisons = []
    for candidate, reference in [
        ("combined_fill", "smooth_fill"),
        ("combined_fill_sdf", "combined_fill"),
        ("combined_unet", "combined_fill"),
    ]:
        for domain in ("smooth", "rough"):

            def grouped(name, domain):
                groups = {}
                for row in tables[name]:
                    if row["domain"] == domain:
                        groups.setdefault(row["group"], []).append(
                            float(row["fluid_rmse"])
                        )
                return {k: np.mean(v) for k, v in groups.items()}

            a, b = grouped(candidate, domain), grouped(reference, domain)
            if a.keys() != b.keys():
                raise ValueError("Unpaired validation groups")
            delta = np.array([v - b[k] for k, v in a.items()])
            boot = rng.choice(delta, (4000, len(delta)), replace=True).mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            comparisons.append(
                {
                    "candidate": candidate,
                    "reference": reference,
                    "domain": domain,
                    "groups": len(delta),
                    "fluid_rmse_difference": delta.mean(),
                    "bootstrap_lower": lo,
                    "bootstrap_upper": hi,
                }
            )
    return comparisons


def export_run(inbox):
    receipt = inbox / ("receipt_" + JOB + ".json")
    result = json.loads(receipt.read_bytes())
    if (result["status"], result["exit_code"], result["job_id"]) != (
        "complete",
        0,
        JOB,
    ):
        raise RuntimeError("The primary scheduler has not certified a successful run")
    if result["request_sha256"] != digest(DEST.parent / "gpu_request.json"):
        raise ValueError("Receipt identifies a different training request")
    expected = ROOT / "artifacts/dual_a_deep" / JOB
    files = {}
    for name, info in result["products"].items():
        p = Path(name)
        if p.parent.resolve() != expected.resolve() or digest(p) != info["sha256"]:
            raise ValueError(f"Unexpected or changed training product {p}")
        files[p.name] = p
    DEST.mkdir(parents=True, exist_ok=True)
    for name, p in files.items():
        shutil.copyfile(p, DEST / name)
    shutil.copyfile(receipt, DEST / "gpu_receipt.json")


def report(data, upstream):
    if revision(upstream) != REV:
        raise ValueError("Pinned upstream revision required")
    sys.path.insert(0, str(upstream / "permFNO"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    receipt = json.loads((DEST / "gpu_receipt.json").read_bytes())
    for p, info in receipt["products"].items():
        # Read Windows paths from the result when replaying on other platforms.
        filename = p.replace("\\", "/").rsplit("/", 1)[-1]
        if not matches_windows_record(DEST / filename, info["sha256"]):
            raise ValueError(f"Archived product differs from receipt: {filename}")
    manifest = ROOT / "reports/dual_a_cpu/manifest.csv"
    sources = json.loads((DEST / "inputs.json").read_bytes())
    if not matches_windows_record(manifest, sources["manifest_sha256"]):
        raise ValueError("Scoring and training manifests differ")
    valid = {
        (r["domain"], int(r["row"])): r
        for r in read_csv(manifest)
        if r["group_split"] == "official_validation"
    }
    checked, summaries = [], []
    with ExitStack() as stack:
        files = {}
        for filename in sorted({r["file"] for r in valid.values()}):
            path = data / filename
            if digest(path) != sources["sources"][filename]:
                raise ValueError("Validation file mismatch")
            files[filename] = stack.enter_context(h5py.File(path))
        for label in MODELS:
            bundle = torch.load(
                DEST / (label + ".pt"), map_location="cpu", weights_only=True
            )
            model = make_model(bundle["kind"]).eval()
            model.load_state_dict(bundle["model"])
            if bundle["scale"] != 0.01 or bundle["seed"] != 42:
                raise ValueError("Training protocol mismatch")
            scores = read_csv(DEST / (label + ".csv"))
            if len(scores) != len(valid) or {
                (r["domain"], int(r["row"])) for r in scores
            } != set(valid):
                raise ValueError("Validation coverage mismatch")
            for domain in ("smooth", "rough"):
                rows = [r for r in scores if r["domain"] == domain]
                if any(
                    r["group"] != valid[domain, int(r["row"])]["group"] for r in rows
                ):
                    raise ValueError("Validation group identity changed")
                summary = {
                    "model": label,
                    "domain": domain,
                    "n": len(rows),
                    "groups": len({r["group"] for r in rows}),
                }
                for column in COLS:
                    values = np.array([float(r[column]) for r in rows])
                    summary[column + "_mean"] = values.mean()
                    summary[column + "_p90"] = np.quantile(values, 0.9)
                summary["median_gpu_ms"] = np.median(
                    [float(r["forward_ms"]) for r in rows]
                )
                summaries.append(summary)
                # A fixed row and a high-error row exercise stored weights and both source transforms.
                selected = {
                    int(r["row"]): r
                    for r in (rows[0], max(rows, key=lambda x: float(x["fluid_rmse"])))
                }
                for i, saved in selected.items():
                    dataset = Fields([valid[domain, i]], files, bundle["with_sdf"])
                    fresh = evaluate(model, dataset, "cpu")[0]
                    for key in COLS:
                        if not np.isclose(
                            fresh[key], float(saved[key]), rtol=1e-3, atol=1e-7
                        ):
                            raise ValueError(
                                f"CPU replay mismatch: {label} {domain} {i} {key}"
                            )
                    checked.append(
                        {
                            "model": label,
                            "domain": domain,
                            "row": i,
                            "cpu_fluid_rmse": fresh["fluid_rmse"],
                            "gpu_fluid_rmse": float(saved["fluid_rmse"]),
                        }
                    )
    for name, rows in [
        ("summary", summaries),
        ("cpu_replay", checked),
        ("paired_rmse", compare_groups()),
    ]:
        with (DEST / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "repo/data/raw")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument(
        "--export-inbox",
        type=Path,
        help="Copy and hash-match completed scheduler products",
    )
    args = parser.parse_args()
    if args.export_inbox:
        export_run(args.export_inbox)
    report(args.data, args.upstream)
