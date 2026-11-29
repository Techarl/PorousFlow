"""Replay the shipped strict and original CUDA CLI settings against the matched one-case probes."""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from g6_models import ROOT, json_save, sha, text_sha
from g7_gpu import gpu_job


def main():
    base = ROOT / "artifacts/g7_models/native/precision"
    report = ROOT / "reports/g7_models/native/precision"
    precision = json.loads((report / "receipt.json").read_bytes())
    rows, files = [], {}
    for mode, role, recipe, seed in (
        ("strict", "dev", "cnn_drop", 42),
        ("original", "test_id", "fill_mixed", 44),
    ):
        sample = precision["probes"][role]
        probe = base / f"probe-{recipe}-{seed}-{role}.npz"
        if (
            sha(probe)
            != precision["extra_export_sha256"][probe.relative_to(ROOT).as_posix()]
        ):
            raise ValueError("Changed precomputed numeric probe")
        with np.load(probe, allow_pickle=False) as f:
            expected = f["strict1" if mode == "strict" else "default1"][0].astype("f8")
            ref8 = f["original"][0].astype("f8")
        args = [
            "scripts/g7_infer.py",
            "--id",
            sample,
            "--recipe",
            recipe,
            "--seed",
            str(seed),
            "--device",
            "cuda",
        ]
        if mode == "original":
            args += ["--cuda-mode", mode]
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            saved = Path(tmp) / "prediction.npz"
            t = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, *args, "--output", str(saved)],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            elapsed = time.perf_counter() - t
            metadata = json.loads(proc.stdout)
            with np.load(saved, allow_pickle=False) as d:
                actual = d["member_pressure"][0].astype("f8")
                if (
                    str(d["precision_mode"]) != mode
                    or metadata["precision_mode"] != mode
                ):
                    raise ValueError("CLI selected an unexpected CUDA precision mode")
                np.testing.assert_array_equal(d["seeds"], [seed])
                np.testing.assert_allclose(
                    d["drop"], metadata["drop"], atol=1e-18, rtol=1e-12
                )
            peak_ratio = float(
                np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
            )
            if peak_ratio > 1e-4:
                raise ValueError(
                    "The CLI exceeded the registered tolerance against its own device mode"
                )
            out = base / f"cli-{mode}-{recipe}-{seed}-{role}.npz"
            if out.exists() and sha(out) != sha(saved):
                raise ValueError(f"Conflicting prior CLI output {out}")
            saved.replace(out)
        files[out.relative_to(ROOT).as_posix()] = sha(out)
        rows.append(
            {
                "mode": mode,
                "role": role,
                "recipe": recipe,
                "seed": seed,
                "id": sample,
                "args": args,
                "wall_s": elapsed,
                "max_over_same_mode_single_case_peak": peak_ratio,
                "max_over_original_batch8_peak": float(
                    np.max(np.abs(actual - ref8)) / np.max(np.abs(ref8))
                ),
                "drop": metadata["drop"],
                "R": metadata["resistance"],
                "flags": metadata["precision_flags"],
            }
        )
    json_save(
        report / "deployment.json",
        {
            "precision_receipt_sha256": text_sha(report / "receipt.json"),
            "deployment_source_sha256": text_sha(ROOT / "scripts/g7_infer.py"),
            "checks": rows,
            "cli_export_sha256": files,
        },
    )
    print("Verified both CUDA CLI modes", flush=True)


if __name__ == "__main__":
    with gpu_job("native-precision-deployment"):
        main()
