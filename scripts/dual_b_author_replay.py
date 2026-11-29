"""Replay released SavedModels with train-only empirical input and output calibration.

Run calibration, then evaluate in a separate process to use the saved transform.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
from dual_b_author_restore import META, NAMES, OUT, ROOT
from PIL import Image
from sklearn.metrics import r2_score

sys.path.insert(0, str(OUT / "lib"))
import openvino as ov

RESULT = ROOT / "reports/dual_b_author"
ROWS = ROOT / "data/metadata/dual_b_rows.tsv"
PART = ROOT / "reports/dual_b_models/geometry_partition.csv"
CONFIGS = list(
    itertools.product(("gray", "binary"), (False, True), (False, True), (1, 255))
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(synthetic):
    parts = pd.read_csv(PART, dtype=str).set_index("sample_id")
    data = []
    with ROWS.open(encoding="utf8", newline="") as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            if (r["role"] == "synthetic") != synthetic:
                continue
            identity = r["sample_id"]
            split = parts.loc[identity, "split"]
            if synthetic and (r["tier"] != "2" or split not in {"train", "dev"}):
                continue
            k = float(r["published_k"])
            if not np.isfinite(k) or k <= 0:
                continue
            data.append(
                {
                    "sample_id": identity,
                    "family": r["family"],
                    "folder": r["folder"],
                    "split": split,
                    "tier": int(r["tier"]),
                    "k": k,
                    "group": parts.loc[identity, "group"],
                    "geometry_path": r["geometry_path"],
                    "sha256": r["geometry_sha256"],
                }
            )
    return pd.DataFrame(data)


def compile_model(name):
    for r in json.loads(META.read_bytes()):
        if r["path"].startswith(name + "/") and sha(OUT / r["path"]) != r["sha256"]:
            raise ValueError(f"Unverified model member {r['path']}")
    core = ov.Core()
    return core.compile_model(
        str(OUT / name),
        "CPU",
        {
            "INFERENCE_NUM_THREADS": 1,
            "NUM_STREAMS": 1,
            "INFERENCE_PRECISION_HINT": "f32",
        },
    )


def load_arrays(table):
    images = []
    for r in table.itertuples():
        raw = (ROOT / r.geometry_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r.sha256:
            raise ValueError(r.sample_id)
        with Image.open(io.BytesIO(raw)) as im:
            img = np.asarray(im.convert("L"), dtype=np.uint8)
            if img.shape != (128, 128):
                raise ValueError(r.sample_id)
            images.append(img)
    return np.stack(images)


def output(model, arr, config):
    kind, transpose, reverse, scale = config
    if kind == "gray":
        x = arr.astype(np.float32) / 255.0
    else:
        x = (arr >= 150).astype(np.float32)
    if transpose:
        x = x.transpose(0, 2, 1)
    if reverse:
        x = 1 - x
    x = np.ascontiguousarray(x[..., None] * scale)
    return np.concatenate(
        [model(x[i : i + 8])[0].reshape(-1) for i in range(0, len(x), 8)]
    ).astype(float)


def measure(k, y):
    pred = np.exp(y)
    return {
        "mae_log": np.mean(np.abs(y - np.log(k))),
        "mape_pct": 100 * np.mean(abs(pred / k - 1)),
        "mae": np.mean(abs(pred - k)),
        "r2": r2_score(k, pred),
        "r2_log": r2_score(np.log(k), y),
    }


def write_json(path, report):
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def calibrate():
    # Calibrate on only synthetic train rows, then screen the locked choice on
    # synthetic dev once. Author's own random training membership is unknown.
    table = rows(True)
    table["order"] = table.sample_id.map(
        lambda s: hashlib.sha256(("author-v1/" + s).encode()).hexdigest()
    )
    ordered = table.sort_values("order")
    train = ordered[ordered.split.eq("train")].groupby("folder", sort=False).head(8)
    dev = ordered[ordered.split.eq("dev")].groupby("folder", sort=False).head(12)
    if set(train.group) & set(dev.group):
        raise ValueError("Calibration group overlap")
    images, dev_images = load_arrays(train), load_arrays(dev)
    k = train.k.to_numpy()
    candidates, records = [], []
    for name in NAMES:
        start = time.perf_counter()
        model = compile_model(name)
        fits = []
        for cfg in CONFIGS:
            out = output(model, images, cfg)
            slope, intercept = np.linalg.lstsq(
                np.column_stack((out, np.ones_like(out))), np.log(k), rcond=None
            )[0]
            y = out * slope + intercept
            result = {
                "model": name,
                "config": list(cfg),
                "slope": slope,
                "intercept": intercept,
                "train_log_mae": float(np.mean(np.abs(y - np.log(k)))),
            }
            fits.append(result)
            candidates.append(result)
        best = min(fits, key=lambda r: r["train_log_mae"]).copy()
        v = output(model, dev_images, best["config"])
        y = best["slope"] * v + best["intercept"]
        met = measure(dev.k.to_numpy(), y)
        best.update(
            calibration_train_rows=len(train),
            screen_dev_rows=len(dev),
            dev=met,
            screen_pass=bool(met["mape_pct"] <= 10 and met["r2_log"] >= 0.9),
            elapsed_s=time.perf_counter() - start,
        )
        scored = dev[["sample_id", "group", "folder", "k"]].copy()
        scored["network_scalar"] = v
        scored["estimated_k"] = np.exp(y)
        scored.to_csv(RESULT / (name + "_dev.csv"), index=False)
        records.append(best)
        print(name, best, flush=True)
    write_json(RESULT / "candidates.json", candidates)
    write_json(
        RESULT / "calibration.json",
        {
            "manifest_sha256": sha(ROWS),
            "partition_sha256": sha(PART),
            "runtime": ov.__version__,
            "models": records,
        },
    )
    pd.concat([train, dev])[["sample_id", "split", "group", "k"]].to_csv(
        RESULT / "calibration_rows.csv", index=False
    )


def evaluate():
    record = json.loads((RESULT / "calibration.json").read_bytes())
    if record["manifest_sha256"] != sha(ROWS) or record["partition_sha256"] != sha(
        PART
    ):
        raise ValueError("Audit rows or split changed after calibration")
    passed = [r for r in record["models"] if r["screen_pass"]]
    if not passed:
        raise ValueError(
            "Neither frozen transform passed the synthetic development screen"
        )
    data = rows(False)
    arr = load_arrays(data)
    predictions = []
    for r in passed:
        model = compile_model(r["model"])
        start = time.perf_counter()
        raw = output(model, arr, r["config"])
        y = r["slope"] * raw + r["intercept"]
        frame = data[["sample_id", "family", "split", "tier", "k"]].copy()
        frame["model"] = r["model"]
        frame["raw_output"] = raw
        frame["estimated_k"] = np.exp(y)
        frame["inference_ms_batch_mean"] = (
            1000 * (time.perf_counter() - start) / len(arr)
        )
        predictions.append(frame)
    pred = pd.concat(predictions)
    pred.to_csv(RESULT / "external_predictions.csv", index=False)
    metrics = []
    for (model, family, split, tier), frame in pred.groupby(
        ["model", "family", "split", "tier"]
    ):
        metrics.append(
            dict(
                model=model,
                family=family,
                split=split,
                tier=int(tier),
                rows=len(frame),
                **measure(frame.k.to_numpy(), np.log(frame.estimated_k.to_numpy())),
            )
        )
    write_json(RESULT / "external_metrics.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "evaluate"])
    args = parser.parse_args()
    RESULT.mkdir(parents=True, exist_ok=True)
    (calibrate if args.stage == "calibrate" else evaluate)()
