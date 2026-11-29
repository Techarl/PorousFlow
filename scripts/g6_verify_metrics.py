"""Recalculate the published G6 member/case metrics from archived native labels and predictions.

Run after `python scripts/g6_artifacts.py restore all`. No model or solver is loaded.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path):
    return json.loads(path.read_bytes())


def verify_digest(path, expected, *, text=False):
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_reference(root, sample, digest, protocol):
    path = root / "artifacts/g6_reference/labels" / sample / "fields.npz"
    verify_digest(path, digest)
    with np.load(path, allow_pickle=False) as native:
        # The model evaluator consumes single-precision targets.
        pressure = native["pressure"].astype("float32")
        active = native["active"].astype(bool)
        solid = native["solid"].astype(bool)
    shape = tuple(protocol["shape_xy"])
    if any(array.shape != shape for array in (pressure, active, solid)):
        raise ValueError(f"Unexpected native field shape for {sample}")
    core = np.zeros_like(active)
    core_x = slice(*protocol["core_x"])
    core[core_x] = active[core_x]
    # Face-adjacent solid cells and the two lateral walls bound the flow.
    adjacent = np.zeros_like(solid)
    adjacent[:, 0] = adjacent[:, -1] = True
    adjacent[1:] |= solid[:-1]
    adjacent[:-1] |= solid[1:]
    adjacent[:, 1:] |= solid[:, :-1]
    adjacent[:, :-1] |= solid[:, 1:]
    return pressure, active, core, adjacent & core


def calculate(pred, reference, taps, contract, scalar):
    truth, active, core, near_wall = reference
    inlet, outlet = taps
    true_drop = truth[inlet].mean(dtype="float64") - truth[outlet].mean(dtype="float64")
    pred_drop = (
        float(pred) if scalar
        else pred[inlet].mean(dtype="float64") - pred[outlet].mean(dtype="float64")
    )
    error = pred_drop - true_drop
    values = {
        "drop_true": true_drop,
        "drop_pred": pred_drop,
        "drop_error": error,
        "drop_abs_error": abs(error),
        "drop_relative_abs": abs(error / true_drop)
        if abs(true_drop) >= contract["weak_drop_floor"] else np.nan,
        "n_core_active": core.sum(),
        "n_near_wall": near_wall.sum(),
    }
    if scalar:
        return values
    difference = pred.astype("float64") - truth
    for metric, mask in (
        ("core_rmse", core),
        ("near_wall_rmse", near_wall),
        ("buffer_rmse", active & ~core),
        ("full_rmse", np.ones_like(core)),
    ):
        values[metric] = np.sqrt(np.mean(difference[mask] ** 2)) if mask.any() else np.nan
    norm = np.linalg.norm(truth[core].astype("float64"))
    values["core_relative_l2"] = np.linalg.norm(difference[core]) / norm if norm else np.nan
    values["below_train_min_fraction"] = (pred[active] < contract["p_train_min"]).mean()
    values["above_train_max_fraction"] = (pred[active] > contract["p_train_max"]).mean()
    return values


def verify(root):
    report = root / "reports/g6_models"
    evaluation = read_json(report / "evaluation.json")
    seal_path = report / "selection.json"
    verify_digest(seal_path, evaluation["seal"], text=True)
    selection = read_json(seal_path)
    if not selection["all_development_selection_finished"] or selection["heldout_labels_opened"]:
        raise ValueError("Invalid development selection seal")
    protocol_path = root / "data/metadata/g6_model_protocol.json"
    verify_digest(protocol_path, selection["protocol"], text=True)
    protocol = read_json(protocol_path)
    contract = read_json(report / "train_contract.json")
    # The contract digest excludes the final hash key.
    contract_hash = contract.pop("hash")
    encoded = json.dumps(contract, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != contract_hash or contract_hash != selection["contract"]:
        raise ValueError("Invalid training-only scaling contract")
    table_path = report / "rows.parquet"
    verify_digest(table_path, evaluation["table_sha256"])
    table = pd.read_parquet(table_path).set_index(["model", "seed", "sample_id"])
    if not table.index.is_unique:
        raise ValueError("Duplicate model/case rows in the published table")
    references = {
        sample: read_reference(root, sample, digest, protocol)
        for sample, digest in evaluation["label_sha256"].items()
    }
    panel = [(member["model"], member["seed"]) for member in selection["members"]]
    if not references or len(panel) != len(set(panel)) or not panel:
        raise ValueError("Empty or duplicated model/case panel")
    expected_rows = {(model, seed, sample) for model, seed in panel for sample in references}
    if set(table.index) != expected_rows or len(references) != evaluation["eval_rows"]:
        raise ValueError("Published table and evaluated model/case membership differ")

    taps = [slice(*limits) for limits in protocol["taps_x"]]
    maximum_difference = 0.0
    checked = 0
    for model, seed in panel:
        scalar = model == "scalar"
        rel = f"artifacts/g6_models/exports/{model}-{seed}.npz"
        verify_digest(root / rel, evaluation["export_sha256"][rel])
        with np.load(root / rel, allow_pickle=False) as archive:
            samples = archive["sample_id"].tolist()
            predictions = archive["drop" if scalar else "pressure"]
        if len(samples) != len(references) or set(samples) != set(references):
            raise ValueError(f"Unexpected export membership in {rel}")
        member_rows = table.xs((model, seed), level=("model", "seed"))
        for sample, pred in zip(samples, predictions, strict=True):
            values = calculate(pred, references[sample], taps, contract, scalar)
            if scalar and not pd.isna(member_rows.at[sample, "core_rmse"]):
                raise ValueError(f"Unexpected field metric for scalar model on {sample}")
            for metric, value in values.items():
                expected = member_rows.at[sample, metric]
                np.testing.assert_allclose(
                    value, expected, rtol=1e-12, atol=1e-16, equal_nan=True,
                    err_msg=f"{model}/{seed}/{sample}: {metric}",
                )
                if np.isfinite(value):
                    maximum_difference = max(maximum_difference, abs(value - expected))
            checked += len(values)
    return {
        "member_case_rows": len(table),
        "unique_cases": len(references),
        "raw_metric_values_compared": checked,
        "max_abs_difference": float(maximum_difference),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(verify(parser.parse_args().root.resolve()), indent=2, allow_nan=False))
