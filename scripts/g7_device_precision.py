"""Measure the CPU/CUDA field mismatch on sealed weights and preserve the original predictions."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from g6_models import ROOT, json_save, sha, text_sha
from g7_cuda_precision import configure, flags
from g7_export_models import verify_confirmation
from g7_gpu import gpu_job
from g7_models import Fixture, Predictor
from g7_training_data import locations, read

PROBES = {"dev": "adam-qsgs4-00263", "test_id": "adam-rspm2-00226"}
LIMIT = 1e-4
FIX = Fixture(128)


def document(path):
    return json.loads(path.read_bytes())


def taps(p):
    return p[:, FIX.upstream].mean((1, 2), dtype="f8") - p[:, FIX.downstream].mean(
        (1, 2), dtype="f8"
    )


def compare(a, b, ids, reference_drops, floor, fields):
    A, B = a.astype("f8"), b.astype("f8")
    if A.shape != B.shape or A.shape != (len(ids), 160, 128):
        raise ValueError("Cannot pair pressure arrays")
    max_abs = np.max(np.abs(A - B), axis=(1, 2))
    peak = np.max(np.abs(B), axis=(1, 2))
    if not np.all(np.isfinite(A) & np.isfinite(B)) or min(peak) <= 0:
        raise ValueError("Invalid pressure comparison")
    dp = np.abs(taps(A) - taps(B))
    return [
        {
            **fields,
            "sample_id": key,
            "max_abs": max_abs[i],
            "reference_peak": peak[i],
            "max_over_reference_peak": max_abs[i] / peak[i],
            "exceeds_registered_limit": max_abs[i] > LIMIT * peak[i],
            "abs_drop_difference": dp[i],
            "abs_R_difference": dp[i] / 32e-6,
            "drop_difference_over_floored_truth": dp[i]
            / max(abs(reference_drops[i]), floor),
        }
        for i, key in enumerate(ids)
    ]


def main():
    run, report, _ = locations("native")
    selection = report / "selection.json"
    seal = document(selection)
    confirmed = verify_confirmation(seal)
    receipt = document(report / "evaluation.json")
    if confirmed != receipt["confirmation_sha256"]:
        raise ValueError("Different primary prediction registration")
    source = ROOT / seal["split_path"]
    roles = sorted(receipt["labels"])
    panels = {role: read("native", {role}, split_path=source) for role in roles}
    for role, key in PROBES.items():
        if panels[role].records[0]["sample_id"] != key:
            raise ValueError("The independently registered first passing probe changed")
    output = run / "precision"
    output.mkdir(parents=True, exist_ok=True)
    dest = report / "precision"
    dest.mkdir(parents=True, exist_ok=True)
    default = flags()
    tf32off_flags = configure("tf32off", default)
    strict_flags = configure("strict", default)
    configure("original", default)
    members, cohorts, files, timings = [], [], {}, []

    def forward(net, x, scale, device, batch):
        start = time.perf_counter()
        with torch.inference_mode():
            out = torch.cat(
                [(net(chunk.to(device)) * scale).cpu() for chunk in x.split(batch)]
            ).numpy()
        timings.append(
            {
                "device": device,
                "batch": batch,
                "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32)
                if device == "cuda"
                else None,
                "cudnn_deterministic": torch.backends.cudnn.deterministic
                if device == "cuda"
                else None,
                "count": len(x),
                "forward_and_transfer_s": time.perf_counter() - start,
            }
        )
        return out

    def archive(member, role, ids):
        p = run / "exports" / f"{member['recipe']}-{member['seed']}-{role}.npz"
        if sha(p) != receipt["export_sha256"][p.relative_to(ROOT).as_posix()]:
            raise ValueError("Original CUDA prediction changed")
        with np.load(p, allow_pickle=False) as d:
            if list(d["sample_id"]) != ids:
                raise ValueError("Changed prediction order")
            return d["pressure"]

    def save(name, **arrays):
        path = output / name
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **arrays)
        if path.exists() and sha(path) != sha(temp):
            temp.unlink()
            raise ValueError(f"Conflicting existing precision companion {path}")
        temp.replace(path)
        files[path.relative_to(ROOT).as_posix()] = sha(path)

    for m in seal["members"]:
        path = ROOT / m["checkpoint"]
        if sha(path) != m["weights_sha256"]:
            raise ValueError("Changed trained weights")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cpu = Predictor(m["recipe"], 128).eval()
        gpu = Predictor(m["recipe"], 128).cuda().eval()
        for net in (cpu, gpu):
            net.load_state_dict(ck["state"])
        scale = ck["scale"]
        floor = scale * m["scale_info"]["eval_floor"]
        rows = []
        for role, key in PROBES.items():
            d = panels[role]
            ids = [r["sample_id"] for r in d.records]
            i = ids.index(key)
            start = i // 8 * 8
            batch = d.x[start : start + 8]
            x = d.x[i : i + 1]
            original = archive(m, role, ids)[i : i + 1]
            pred = {
                "original": original,
                "cpu1": forward(cpu, x, scale, "cpu", 1),
                "cpu8": forward(cpu, batch, scale, "cpu", 8)[i - start : i - start + 1],
            }
            for name, mode in (
                ("default", "original"),
                ("tf32off", "tf32off"),
                ("strict", "strict"),
            ):
                configure(mode, default)
                pred[name + "1"] = forward(gpu, x, scale, "cuda", 1)
                pred[name + "8"] = forward(gpu, batch, scale, "cuda", 8)[
                    i - start : i - start + 1
                ]
            pairs = (
                ("default8", "original"),
                ("cpu1", "original"),
                ("cpu1", "strict8"),
                ("cpu1", "strict1"),
                ("cpu1", "tf32off8"),
                ("tf32off8", "strict8"),
                ("strict8", "original"),
                ("default1", "default8"),
                ("strict1", "strict8"),
                ("cpu1", "cpu8"),
            )
            meta = {"role": role, "recipe": m["recipe"], "seed": m["seed"]}
            truth = taps(d.p[i : i + 1].numpy())
            for a, b in pairs:
                rows.extend(
                    compare(
                        pred[a],
                        pred[b],
                        [key],
                        truth,
                        floor,
                        {**meta, "candidate": a, "reference": b},
                    )
                )
            save(
                f"probe-{m['recipe']}-{m['seed']}-{role}.npz",
                sample_id=np.asarray([key]),
                **pred,
            )
        members.extend(rows)
        if m["recipe"] in ("cnn_drop", "fill_drop", "sdf_drop", "fill_mixed"):
            for role, d in panels.items():
                ids = [r["sample_id"] for r in d.records]
                if not ids:
                    continue
                original = archive(m, role, ids)
                cpu1 = forward(cpu, d.x, scale, "cpu", 1)
                cpu8 = forward(cpu, d.x, scale, "cpu", 8)
                configure("original", default)
                default8 = forward(gpu, d.x, scale, "cuda", 8)
                configure("strict", default)
                strict8 = forward(gpu, d.x, scale, "cuda", 8)
                truth = taps(d.p.numpy())
                meta = {"role": role, "recipe": m["recipe"], "seed": m["seed"]}
                for a, b, x, y in (
                    ("cpu1", "original", cpu1, original),
                    ("cpu1", "strict8", cpu1, strict8),
                    ("cpu8", "strict8", cpu8, strict8),
                    ("cpu1", "cpu8", cpu1, cpu8),
                    ("default8", "original", default8, original),
                    ("strict8", "original", strict8, original),
                ):
                    cohorts.extend(
                        compare(
                            x,
                            y,
                            ids,
                            truth,
                            floor,
                            {**meta, "candidate": a, "reference": b},
                        )
                    )
                save(
                    f"strict-{m['recipe']}-{m['seed']}-{role}.npz",
                    sample_id=np.asarray(ids),
                    pressure=strict8,
                )
    configure("original", default)

    def table(rows, name):
        df = pd.DataFrame(rows)
        df.to_csv(dest / (name + "_cases.csv"), index=False)
        if df.empty:
            return []
        group = (
            df.groupby(["recipe", "candidate", "reference"])
            .agg(
                observations=("sample_id", "size"),
                cases=("sample_id", "nunique"),
                failures=("exceeds_registered_limit", "sum"),
                max_pixel_over_peak=("max_over_reference_peak", "max"),
                max_abs_drop_difference=("abs_drop_difference", "max"),
                max_abs_R_difference=("abs_R_difference", "max"),
                max_drop_over_floored_truth=(
                    "drop_difference_over_floored_truth",
                    "max",
                ),
            )
            .reset_index()
        )
        group.to_csv(dest / (name + "_summary.csv"), index=False)
        return group.to_dict("records")

    sums = table(members, "probe")
    full = table(cohorts, "cohort")
    pd.DataFrame(timings).to_csv(dest / "forward_timings.csv", index=False)
    json_save(
        dest / "receipt.json",
        {
            "source_sha256": text_sha(Path(__file__)),
            "precision_mode_code_sha256": text_sha(
                ROOT / "scripts/g7_cuda_precision.py"
            ),
            "confirmation_sha256": confirmed,
            "primary_export_receipt_sha256": text_sha(report / "evaluation.json"),
            "probes": PROBES,
            "cohort_recipes": ["fill_drop", "sdf_drop", "fill_mixed", "cnn_drop"],
            "field_fraction_definition": "max_xy |candidate-reference| / max_xy |comparison reference|, float64 over full x/y field including solids",
            "engineering_fraction_definition": "absolute difference of fixed tap drops divided by maximum of absolute numerical reference drop and 1% of training median drop; resistance uses imposed Q=32e-6",
            "threshold_max_pixel_over_comparison_reference_peak": LIMIT,
            "original_export_replaced": False,
            "default_flags": default,
            "tf32off_flags": tf32off_flags,
            "strict_flags": strict_flags,
            "device": torch.cuda.get_device_name(),
            "pytorch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cpu_threads": torch.get_num_threads(),
            "mkldnn": torch.backends.mkldnn.enabled,
            "environment_overrides": {
                key: os.environ.get(key)
                for key in (
                    "NVIDIA_TF32_OVERRIDE",
                    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                    "CUBLAS_WORKSPACE_CONFIG",
                )
            },
            "probe_summaries": sums,
            "cohort_summaries": full,
            "extra_export_sha256": files,
        },
    )
    print(
        len(members),
        "probe pairs",
        len(cohorts),
        "cohort pairs",
        len(files),
        "files",
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with gpu_job("native-device-precision"):
        main()
