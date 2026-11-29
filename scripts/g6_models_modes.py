"""Train-only observed-fluid decompositions and true-field development projections."""

import time

import numpy as np
from g6_models import DOWN, REPORT, UP, A, B, json_save, tap_drop
from g6_models_train import read_split
from g6_smooth_pod import complete_pod, masked_pod
from threadpoolctl import threadpool_limits


def as_matrix(name):
    rows = read_split({name})
    field = rows.p.numpy().astype(np.float64)
    drop = tap_drop(rows.p.double()).numpy()
    mask = rows.active.numpy()
    x = np.arange(field.shape[1])
    xu, xd = x[UP].mean(), x[DOWN].mean()
    trend = drop[:, None, None] * (xd - x[None, :, None]) / (xd - xu)
    core = field[:, A:B].reshape(len(field), -1)
    mask_core = mask[:, A:B].reshape(len(field), -1)
    matrix = {
        "whole": field.reshape(len(field), -1),
        "fluid": core,
        "detrended": (field - trend)[:, A:B].reshape(len(field), -1),
        "weight": mask_core,
        "drop": drop,
    }
    info = {
        "rows": len(rows.records),
        "active_observations": int(mask_core.sum()),
        "core_sites_with_observations": int(mask_core.any(0).sum()),
        "core_sites_common_to_all": int(mask_core.all(0).sum()),
        "training_label_ids" if name == "train" else "development_label_ids": [
            r["sample_id"] for r in rows.records
        ],
    }
    return matrix, info


def main():
    started = time.perf_counter()
    train, training = as_matrix("train")
    dev, development = as_matrix("dev")
    results = {
        "role": "Train/development diagnostics only; bases use train observations. Development mode coefficients and detrending use true fields/drops, unavailable to predictors.",
        "mask": "Active core pore sites weighted 1, absent sites weight 0. The complete-domain output separately includes documented inactive zero filler.",
        "trend": "True tap difference times (downstream_tap_center - x) / tap_center_separation.",
        "train": training,
        "dev": development,
        "whole": complete_pod(train, dev, "whole"),
        "fluid": masked_pod(train, dev, "fluid"),
        "detrended": masked_pod(train, dev, "detrended"),
    }
    results["cpu_wall_s"] = time.perf_counter() - started
    json_save(REPORT / "train_pressure_modes.json", results)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
