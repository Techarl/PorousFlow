"""Replay the geometry-only native inference CLI and compare all three seeds to sealed GPU exports."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_propagation

ROOT = Path(__file__).resolve().parents[1]
CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
FLUX = 32e-6
MAX_REL_TO_CASE_PEAK = 1e-4


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def call(source, recipe, dest):
    start = time.perf_counter()
    result = subprocess.run(
        [
            sys.executable,
            "scripts/g7_infer.py",
            *source,
            "--device",
            "cpu",
            "--recipe",
            recipe,
            "--output",
            str(dest),
        ],
        check=False,
        cwd=ROOT,
        env=CPU_ENV,
        capture_output=True,
        text=True,
    )
    return result, time.perf_counter() - start


def drop(field):
    return field[..., 4:12, :].mean((-1, -2), dtype="f8") - field[..., 148:156, :].mean(
        (-1, -2), dtype="f8"
    )


def same_geometry_entries(key, mask, tmp, first_file, first_option):
    recipe = "fill_drop"
    alternate = ["--mask", str(mask)] if first_option == "--id" else ["--id", key]
    second = tmp / "entry-alternative.npz"
    result, elapsed = call(alternate, recipe, second)
    if result.returncode:
        raise RuntimeError(f"CPU alternate entry failed: {result.stderr}")
    with np.load(first_file) as one, np.load(second) as two:
        if set(one.files) != set(two.files):
            raise ValueError("Geometry API entry fields differ")
        for field in one.files:
            np.testing.assert_array_equal(one[field], two[field], err_msg=field)
    return {
        "recipe": recipe,
        "seeds": [42, 43, 44],
        "same_array_fields": len(one.files),
        "all_values_bitwise_equal": True,
        "additional_cli_seconds": elapsed,
    }


def check(role):
    directory = ROOT / "reports/g7_models/native"
    selection = read(directory / "selection.json")
    evaluation = read(directory / "evaluation.json")
    if selection["domain"] != "native" or selection["heldout_labels_opened"] != 0:
        raise ValueError("Unsealed selection")
    seal = hashlib.sha256(
        (directory / "selection.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if seal != evaluation["selection_sha256"]:
        raise ValueError("Wrong selection")
    members = evaluation["labels"][role]
    item = next(
        r
        for r in read(ROOT / selection["split_path"])["rows"]
        if r["split"] == role and r["id"] in members
    )
    key = item["id"]
    mask_path = ROOT / item["mask_path"]
    if sha(mask_path) != item["mask_sha256"]:
        raise ValueError("Wrong core mask")
    solid = np.pad(np.load(mask_path), ((16, 16), (0, 0)))
    ports = np.zeros_like(solid)
    ports[[0, -1]] = True
    active = binary_propagation(ports, mask=~solid)
    by_recipe = {}
    entry_identity = None
    with tempfile.TemporaryDirectory(prefix="g7-cpu-check-") as temp:
        tmp = Path(temp)
        recipes = sorted({m["recipe"] for m in selection["members"]})
        for i, recipe in enumerate(recipes):
            out = tmp / f"{recipe}.npz"
            source = ["--id", key] if i % 2 == 0 else ["--mask", str(mask_path)]
            run, elapsed = call(source, recipe, out)
            if run.returncode:
                raise RuntimeError(f"{recipe} CPU invocation failed: {run.stderr}")
            if recipe == "fill_drop":
                entry_identity = same_geometry_entries(
                    key, mask_path, tmp, out, source[0]
                )
            expected = []
            files = []
            with np.load(out) as f:
                np.testing.assert_array_equal(solid, f["solid"])
                np.testing.assert_array_equal(active, f["active"])
                np.testing.assert_array_equal([42, 43, 44], f["seeds"])
                member = f["member_pressure"]
                mean = member.mean(axis=0, dtype="f8")
                if member.shape != (3, 160, 128) or not np.isfinite(member).all():
                    raise ValueError("Malformed CPU fields")
                np.testing.assert_array_equal(mean, f["pressure"])
                np.testing.assert_allclose(drop(member), f["member_drop"], rtol=1e-10)
                np.testing.assert_allclose(drop(mean), f["drop"], rtol=1e-10)
                np.testing.assert_allclose(
                    drop(mean) / FLUX, f["resistance"], rtol=1e-10
                )
                np.testing.assert_equal(f["imposed_flux"], FLUX)
                for seed in [42, 43, 44]:
                    (m,) = (
                        m
                        for m in selection["members"]
                        if m["seed"] == seed and m["recipe"] == recipe
                    )
                    path = ROOT / m["checkpoint"]
                    if sha(path) != m["weights_sha256"]:
                        raise ValueError("Changed weights")
                    files.append(m["weights_sha256"])
                    name = (
                        f"artifacts/g7_models/native/exports/{recipe}-{seed}-{role}.npz"
                    )
                    if sha(ROOT / name) != evaluation["export_sha256"][name]:
                        raise ValueError("Changed prediction cache")
                    with np.load(ROOT / name) as export:
                        (idx,) = np.flatnonzero(export["sample_id"] == key)
                        expected.append(export["pressure"][idx])
                np.testing.assert_array_equal(f["weights_sha256"], files)
                for name, value in (
                    ("geometry_sha256", item["mask_sha256"]),
                    ("selection_sha256", seal),
                    ("recipe", recipe),
                ):
                    np.testing.assert_equal(f[name].item(), value)
            expected = np.asarray(expected).astype("f8")
            delta = np.max(np.abs(member - expected), axis=(1, 2))
            scale = np.max(np.abs(expected), axis=(1, 2))
            if not np.all(scale > 0):
                raise ValueError(f"Zero peak in sealed predictions: {recipe}")
            by_recipe[recipe] = {
                "seed_order": [42, 43, 44],
                "exceeding_tolerance": [
                    int(v)
                    for v in np.asarray([42, 43, 44])[
                        delta > scale * MAX_REL_TO_CASE_PEAK
                    ]
                ],
                "input_type": source[0][2:],
                "max_abs_per_seed": delta.tolist(),
                "rel_to_peak_per_seed": (delta / scale).tolist(),
                "abs_drop_delta_per_seed": np.abs(
                    drop(member) - drop(expected)
                ).tolist(),
                "cli_seconds": elapsed,
            }
        disconnected = tmp / "allsolid.npy"
        np.save(disconnected, np.ones((128, 128), dtype=bool))
        dest = tmp / "invalid.npz"
        failed, _ = call(["--mask", str(disconnected)], recipes[0], dest)
        if (
            failed.returncode == 0
            or "No face-connected" not in failed.stderr
            or dest.exists()
        ):
            raise ValueError("Disconnected geometry did not fail cleanly")
    return {
        "sample_id": key,
        "sample_selection": "first qualified case in registered split order",
        "split": role,
        "geometry_sha256": item["mask_sha256"],
        "selection_sha256": seal,
        "cli_device": "cpu",
        "archived_device": evaluation["inference_device"],
        "recipes": by_recipe,
        "id_mask_entry_identity": entry_identity,
        "max_relative_field_tolerance": MAX_REL_TO_CASE_PEAK,
        "disconnected_rejected": True,
    }


def compare_development_exports():
    folder = ROOT / "reports/g7_models/native"
    cpu = read(folder / "development_exports.json")
    gpu = read(folder / "evaluation.json")
    if (
        cpu["selection_sha256"] != gpu["selection_sha256"]
        or cpu["inference_device"] != "cpu"
        or set(cpu["roles"]) != {"train", "dev"}
    ):
        raise ValueError("Device exports do not identify the same fitted panel")
    stats = []
    rates = []
    tap_fractions = []
    references = {}
    for role in cpu["roles"]:
        for sample, sig in gpu["labels"][role].items():
            record = read(
                ROOT / "artifacts/g7_reference/labels" / sample / "result.json"
            )
            if record["fields_sha256"] != sig:
                raise ValueError("Changed response scale for device diagnosis")
            references[sample] = record["drop"]
    floor = 0.01 * np.median([references[k] for k in gpu["labels"]["train"]])
    for name, digest in sorted(cpu["export_sha256"].items()):
        rel = Path(name)
        if rel.parent.as_posix() != "artifacts/g7_models/native/development_exports":
            raise ValueError("Unexpected development export path")
        other = (rel.parent.parent / "exports" / rel.name).as_posix()
        if (
            sha(ROOT / rel) != digest
            or sha(ROOT / other) != gpu["export_sha256"][other]
        ):
            raise ValueError("Changed pre-confirmation or final neural export")
        role = rel.stem.rsplit("-", 1)[1]
        if role not in cpu["roles"]:
            raise ValueError("Foreign population in development device check")
        with np.load(ROOT / rel) as left, np.load(ROOT / other) as right:
            ls = left["sample_id"].tolist()
            rs = right["sample_id"].tolist()
            if (
                len(ls) != len(set(ls))
                or len(rs) != len(set(rs))
                or set(ls) != set(rs)
                or set(ls) != set(gpu["labels"][role])
            ):
                raise ValueError("Different populations across devices")
            rg = {sample: i for i, sample in enumerate(rs)}
            x = left["pressure"].astype("f8")
            y = right["pressure"][[rg[sample] for sample in ls]].astype("f8")
        if (
            x.shape != (len(ls), 160, 128)
            or y.shape != x.shape
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Nonfinite native device export")
        absdiff = np.max(np.abs(x - y), axis=(1, 2))
        peak = np.max(np.abs(y), axis=(1, 2))
        if not np.all(peak > 0):
            raise ValueError("Zero-peak pressure predictions in device panel")
        scaled = absdiff / peak
        tap_fraction = np.abs(drop(x) - drop(y)) / np.maximum(
            [abs(references[k]) for k in ls], floor
        )
        rates.extend(scaled.tolist())
        tap_fractions.extend(tap_fraction.tolist())
        worst = int(np.argmax(scaled))
        stats.append(
            {
                "member_role": rel.stem,
                "cases": len(ls),
                "field_values": x.size,
                "max_absolute_difference": float(absdiff.max()),
                "max_relative_to_own_case_peak": float(scaled[worst]),
                "argmax_case": ls[worst],
                "max_drop_difference_over_floored_reference": float(tap_fraction.max()),
                "max_abs_tap_drop_difference": float(np.max(np.abs(drop(x) - drop(y)))),
                "cases_exceeding_registered_tolerance": int(
                    (scaled > MAX_REL_TO_CASE_PEAK).sum()
                ),
            }
        )
    if len(stats) != 36:
        raise ValueError(
            "Need eighteen members on both training and development populations"
        )
    return {
        "field_values_compared": sum(k["field_values"] for k in stats),
        "cases_across_members": sum(k["cases"] for k in stats),
        "max_relative_field_tolerance": MAX_REL_TO_CASE_PEAK,
        "cases_exceeding_tolerance": sum(
            k["cases_exceeding_registered_tolerance"] for k in stats
        ),
        "median_p95_max_field_peak_ratio": np.quantile(rates, [0.5, 0.95, 1]).tolist(),
        "median_p95_max_drop_difference_over_floored_reference": np.quantile(
            tap_fractions, [0.5, 0.95, 1]
        ).tolist(),
        "reference_drop_floor": float(floor),
        "files": stats,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = {role: check(role) for role in ("dev", "test_id")}
    result["all_sealed_train_dev"] = compare_development_exports()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    if result["all_sealed_train_dev"]["cases_exceeding_tolerance"] or any(
        r["exceeding_tolerance"]
        for role in ("dev", "test_id")
        for r in result[role]["recipes"].values()
    ):
        raise ValueError(
            "Published CPU vs GPU fields exceeded the prespecified per-case peak tolerance"
        )
