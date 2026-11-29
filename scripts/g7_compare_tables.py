"""Compare regenerated CSV and Parquet cells with an immutable committed table directory."""

import argparse
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def compare(directory, revision):
    path = (ROOT / directory).resolve()
    if not path.is_relative_to(ROOT / "reports"):
        raise ValueError("Expected an in-repository report directory")
    relative = path.relative_to(ROOT).as_posix()
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    files = (
        git("ls-tree", "-r", "--name-only", commit, "--", relative + "/")
        .decode()
        .splitlines()
    )
    tables = []
    for name in sorted(files):
        if not name.endswith((".csv", ".parquet")):
            continue
        original = git("show", f"{commit}:{name}")
        generated = ROOT / name
        text = name.endswith(".csv")

        if text:
            ref = pd.read_csv(io.BytesIO(original), float_precision="round_trip")
            obs = pd.read_csv(generated, float_precision="round_trip")
        else:
            ref = pd.read_parquet(io.BytesIO(original))
            obs = pd.read_parquet(generated)
        if list(ref.columns) != list(obs.columns) or len(ref) != len(obs):
            raise ValueError(f"Different table structure: {name}")
        count = 0
        max_abs = 0.0
        for col in ref:
            if (
                not pd.api.types.is_numeric_dtype(ref[col])
                or pd.api.types.is_integer_dtype(ref[col])
                or pd.api.types.is_bool_dtype(ref[col])
            ):
                pd.testing.assert_series_equal(
                    ref[col], obs[col], check_dtype=False, check_exact=True
                )
                continue
            a, b = ref[col].to_numpy(dtype="f8"), obs[col].to_numpy(dtype="f8")
            different = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            if np.any(different):
                np.testing.assert_allclose(
                    a, b, rtol=1e-8, atol=5e-14, equal_nan=True, err_msg=f"{name}/{col}"
                )
                count += int(different.sum())
                max_abs = max(
                    max_abs, float(np.max(np.abs(a[different] - b[different])))
                )
        raw = generated.read_bytes()
        tables.append(
            {
                "file": name,
                "rows": len(ref),
                "columns": len(ref.columns),
                "exact_all_cells": count == 0,
                "byte_identical_after_csv_newline_normalization": original
                == (raw.replace(b"\r\n", b"\n") if text else raw),
                "differing_numeric_cells": count,
                "max_numeric_abs_difference": max_abs,
            }
        )
    if not tables:
        raise ValueError(
            "No committed CSV or Parquet tables in the requested directory"
        )
    return {
        "source_commit": commit,
        "tables": tables,
        "rows": sum(x["rows"] for x in tables),
        "exact_tables": sum(x["exact_all_cells"] for x in tables),
        "cells": sum(x["rows"] * x["columns"] for x in tables),
        "differing_numeric_cells": sum(x["differing_numeric_cells"] for x in tables),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Repository-relative report directory")
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", required=True, type=Path)
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(compare(a.directory, a.commit), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
