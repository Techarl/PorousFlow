"""Check label-free geometry prediction against the sealed case-level study and time development inputs."""

import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from g7_geometry_predict import load_baselines, predict_mask
from g7_native_data import FIX, ROOT, document, selected_split


def main():
    out = ROOT / "reports/g7_results/native"
    selection = document(ROOT / "reports/g7_models/native/selection.json")
    split = selected_split(selection, "data/metadata/g7_split.json")
    rows = {r["sample_id"]: r for r in document(split)["rows"]}
    expected = pd.read_parquet(out / "members.parquet")
    recipes = {
        "linear_pressure": "geometry_log_ridge_profile",
        "pod_pressure": "geometry_amplitude_pod",
    }
    expected = expected[expected.model.isin(recipes.values())].set_index(
        ["sample_id", "model"]
    )
    if not expected.index.is_unique:
        raise ValueError("Duplicate geometry-model result")
    start = time.perf_counter()
    simple, shape, signature = load_baselines()
    setup = time.perf_counter() - start
    dev = selection["dev_ids"]
    others = sorted(set(expected.index.get_level_values("sample_id")) - set(dev))
    timings = []
    worst = {"drop": 0.0, "core_rmse": 0.0}
    for key in [*dev, *others]:
        row = rows[key]
        start = time.perf_counter()
        result = predict_mask(ROOT / row["mask_path"], simple, shape)
        dt = time.perf_counter() - start
        if result["geometry_sha256"] != row["mask_sha256"]:
            raise ValueError("Geometry checksum mismatch")
        if key in dev:
            timings.append(dt)
        # Only the checker reads a target. Both fields have already been produced from the mask.
        with np.load(
            ROOT / "artifacts/g7_reference/labels" / key / "fields.npz",
            allow_pickle=False,
        ) as data:
            active = data["active"][FIX.core]
            target = data["pressure"][FIX.core][active]
        for field, name in recipes.items():
            observation = expected.loc[(key, name)]
            drop = FIX.drop(result[field])
            rmse = float(
                np.sqrt(np.mean((result[field][FIX.core][active] - target) ** 2))
            )
            for metric, observed, official in (
                ("drop", drop, observation.drop_pred),
                ("core_rmse", rmse, observation.core_rmse),
            ):
                np.testing.assert_allclose(observed, official, rtol=1e-11, atol=1e-17)
                worst[metric] = max(worst[metric], abs(observed - official))
    solver_sum = sum(
        document(ROOT / "artifacts/g7_reference/labels" / key / "result.json")[
            "process_wall_s"
        ]
        for key in dev
    )
    total = setup + sum(timings)
    receipt = dict(
        cases=len(dev) + len(others),
        scored_fields=len(expected),
        max_absolute_difference=worst,
        development_cases=len(dev),
        model_load_s=setup,
        serial_development_predict_s=sum(timings),
        total_s=total,
        development_solver_worker_s=solver_sum,
        time_ratio=solver_sum / total,
        cpu_threads=1,
        reused_fields=False,
        signature=signature,
        timing_scope="Both geometry predictors together, same host; verified model loading once, per-case mask bytes, geometry measurements, fields and tap readouts. Excludes process startup, output I/O and validation against reference.",
    )
    (out / "geometry_predict_check.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
