"""Fit and freeze geometry-only baselines and evaluate their train/development ability."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from g7_amplitude_shape import AmplitudeShape
from g7_native_data import FIX, ROOT, digest, document, read_case
from g7_scoring import SimpleFits, score, summarized
from threadpoolctl import threadpool_limits

OUT = ROOT / "reports/g7_native_baselines"
BIN = ROOT / "artifacts/g7_baselines"
NAMES = (*SimpleFits.names, "geometry_amplitude_pod")


def native_cases(roles, split):
    out = []
    failures = []
    for row in document(split)["rows"]:
        if row["split"] not in roles:
            continue
        folder = ROOT / "artifacts/g7_reference/labels" / row["sample_id"]
        if not (folder / "result.json").is_file():
            raise ValueError(
                f"Requested population has a pending label: {row['sample_id']}"
            )
        result = document(folder / "result.json")
        if result["status"] == "passed":
            out.append(read_case(row, folder))
        else:
            failures.append(
                dict(
                    sample_id=row["sample_id"],
                    split=row["split"],
                    status=result["status"],
                )
            )
    return out, failures


def fit_from(cases, fixture=FIX, *, group_equal=True):
    simple = SimpleFits(cases, fixture, group_equal=group_equal)
    return simple, AmplitudeShape(cases, simple)


def predictions(simple, shape, cases):
    for name in NAMES:
        fields = [
            shape.predict(c)
            if name == "geometry_amplitude_pod"
            else simple.predict(name, c)
            for c in cases
        ]
        yield name, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", type=Path, default=ROOT / "data/metadata/g7_split.json"
    )
    parser.add_argument("--tag", default="initial", choices=("initial", "expanded"))
    args = parser.parse_args()
    if (
        document(ROOT / "reports/g7_reference_qualification.json")["qualified"]
        is not True
    ):
        raise ValueError("Reference qualification required")
    tr, ft = native_cases({"train"}, args.split)
    dv, fd = native_cases({"dev"}, args.split)
    if len(tr) < 8 or not dv:
        raise ValueError("Fit data incomplete")
    fit, shape = fit_from(tr)
    local = BIN / args.tag
    local.mkdir(exist_ok=True, parents=True)
    out = OUT / args.tag
    out.mkdir(exist_ok=True, parents=True)

    def label_digest(c):
        return document(
            ROOT / "artifacts/g7_reference/labels" / c.meta["sample_id"] / "result.json"
        )["fields_sha256"]

    sources = {c.meta["sample_id"]: label_digest(c) for c in tr}
    metadata = dict(
        training=sources,
        fitting_weight="Each geometry group contributes total weight one. Floors and bins use training cases.",
        development={c.meta["sample_id"]: label_digest(c) for c in dv},
        failures=ft + fd,
        split_sha256_lf=digest(args.split, text=True),
        simple=fit.record(),
        implementation_sha256_lf={
            f: digest(Path(__file__).with_name(f), text=True)
            for f in (
                "g7_predict_baselines.py",
                "g7_native_data.py",
                "g7_scoring.py",
                "g7_amplitude_shape.py",
            )
        },
    )
    path = out / "fit.json"
    if path.exists() and document(path)["fit"] != metadata:
        raise ValueError("Different inputs for archived baseline fit")
    weights = local / "weights.npz"
    np.savez_compressed(
        weights,
        mean_field=fit.mean_field,
        shape_center=shape.center,
        shape_basis=shape.basis,
        shape_xmean=shape.xmean,
        shape_xstd=shape.xstd,
        shape_weights=shape.weights,
        shape_bias=shape.bias,
    )
    rows = []
    for name, preds in predictions(fit, shape, tr + dv):
        rows.extend(
            score(c, p, name, 0, fit) for c, p in zip(tr + dv, preds, strict=True)
        )
    data = pd.DataFrame(rows)
    data.to_parquet(out / "rows.parquet", index=False)
    summarized(data).to_csv(out / "summary.csv", index=False)
    path.write_text(
        json.dumps(
            dict(
                fit=metadata,
                weights=weights.relative_to(ROOT).as_posix(),
                weights_sha256=digest(weights),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    print(len(tr), len(dv), "native train/dev baseline fits sealed", flush=True)


def restore_fit(tag):
    record = document(OUT / tag / "fit.json")
    weights = ROOT / record["weights"]
    if digest(weights) != record["weights_sha256"]:
        raise ValueError("Baseline weights changed")
    values = record["fit"]["simple"]
    simple = SimpleFits.__new__(SimpleFits)
    simple.fixture = FIX
    for k in ("mean_drop", "drop_floor", "rms_floor", "resistance_floor"):
        setattr(simple, k, values[k])
    simple.intercept = values["log_intercept"]
    simple.bin_edges = {k: np.asarray(v) for k, v in values["bin_edges"].items()}
    for k in ("weights", "xmean", "xstd"):
        setattr(simple, k, np.asarray(values[k]))
    shape = AmplitudeShape.__new__(AmplitudeShape)
    shape.simple = simple
    with np.load(weights, allow_pickle=False) as f:
        simple.mean_field = f["mean_field"]
        for k in ("center", "basis", "xmean", "xstd", "weights", "bias"):
            setattr(shape, k, f["shape_" + k])
    return simple, shape, record


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
