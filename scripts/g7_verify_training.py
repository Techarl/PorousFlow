"""Audit native training-only scales, grouped exposures, checkpoint selection and the expansion gate."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/g7_models/native"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def native_training_values(record, memo):
    ratios = []
    drops = []
    for sample, expected in record["train"].items():
        if sample not in memo:
            path = ROOT / "artifacts/g7_reference/labels" / sample / "fields.npz"
            if sha(path) != expected:
                raise ValueError("Training label integral differs")
            with np.load(path) as d:
                p = d["pressure"]
                active = d["active"]
                if np.any(p[~active] != 0):
                    raise ValueError("Inactive native cells have target")
                memo[sample] = (
                    expected,
                    np.square(p).sum() / active.sum(),
                    p[4:12].mean() - p[148:156].mean(),
                )
        digest, ratio, drop = memo[sample]
        if digest != expected:
            raise ValueError("Inconsistent training label hash")
        ratios.append(ratio)
        drops.append(drop)
    return np.array(ratios), np.array(drops)


def scales(record, groups, memo):
    rms2, drops = native_training_values(record, memo)
    memberships = [groups[k]["group_id"] for k in record["train"]]
    counts = Counter(memberships)
    w = np.array([1 / counts[k] for k in memberships])
    amplitude = np.sqrt(np.average(rms2, weights=w))
    normalized = drops / amplitude
    requested = [0.5, 0.1, 1 / 3, 2 / 3]
    if max(counts.values()) > 1:
        order = np.argsort(normalized)
        weights = w[order]
        grid = (weights.cumsum() - 0.5 * weights) / weights.sum()
        q = np.interp(requested, grid, normalized[order])
    else:
        q = np.quantile(normalized, requested)
    return np.r_[amplitude, q[0], q[1], 0.01 * q[0], q[2:]], len(counts)


def fields(contract, groups, dev, weights_sha, memo):
    if set(contract["train"]) & set(contract["dev"]) or set(contract["dev"]) != set(
        dev
    ):
        raise ValueError("Training/development assignment changed")
    if any(
        groups[k]["split"] != role for role in ["train", "dev"] for k in contract[role]
    ):
        raise ValueError("Foreign split member in native fit")
    if {groups[k]["group_id"] for k in contract["train"]} & {
        groups[k]["group_id"] for k in dev
    }:
        raise ValueError("Related training/development cases")
    root = ROOT / weights_sha["checkpoint"]
    trace = read(root.with_name("finished.json"))
    if (
        sha(root) != weights_sha["weights_sha256"]
        or trace["weights_sha256"] != weights_sha["weights_sha256"]
    ):
        raise ValueError("Checkpoint differs from selection")
    logs = trace["trace"]
    expected = list(
        range(trace["steps"] // 20, trace["steps"] + 1, trace["steps"] // 20)
    )
    if [t["step"] for t in logs] != expected or len(expected) != 20:
        raise ValueError("Missing checkpoint-selection evaluation")
    guard = 1.1 * min(t["absolute"] for t in logs)
    candidate = min(
        (t for t in logs if t["absolute"] <= guard),
        key=lambda t: (t["balanced"], t["absolute"], t["step"]),
    )
    if candidate["step"] != trace["selected_step"]:
        raise ValueError(
            "Stored checkpointer missed its optimum at the declared absolute-error guard"
        )
    for name in ("absolute", "balanced"):
        np.testing.assert_allclose(
            candidate[name], trace["metrics"]["dev"][name], rtol=1e-6
        )
    norm, n = scales(contract, groups, memo)
    have = trace["scale_info"]
    got = np.array(
        [
            have["scale"],
            have["drop_median"],
            have["mix_floor"],
            have["eval_floor"],
            *have["tertiles"],
        ]
    )
    # Recompute from source float64 stored pressure; the trainer materializes float32 tensors.
    np.testing.assert_allclose(got, norm, rtol=2e-6, atol=1e-13)
    bpe = math.ceil(n / contract["batch"])
    if math.ceil(trace["steps"] / bpe) != trace["epochs_started"]:
        raise ValueError("Stated epochs disagree with equal-geometry-group exposure")
    return {
        "name": trace["name"],
        "observations": len(contract["train"]),
        "groups": n,
        "epochs_started": trace["epochs_started"],
        "selected": trace["selected_step"],
        "max_scale_relative_difference": float(np.max(np.abs(got / norm - 1))),
    }


def initial_fingerprint(recipe, seed):
    import torch
    from g7_models import Predictor

    # Parameter tensors are initialized on CPU before the training model moves to CUDA.
    torch.manual_seed(seed)
    state = Predictor(recipe, 128).state_dict()
    fingerprint = hashlib.sha256()
    for key, value in state.items():
        data = value.detach().contiguous().numpy()
        fingerprint.update(
            key.encode() + bytes(1) + str(data.dtype).encode() + bytes(1)
        )
        fingerprint.update(np.asarray(data.shape, dtype="<i8").tobytes())
        fingerprint.update(data.tobytes())
    return fingerprint.hexdigest()


def verify_curve(path, dev_ids):
    proposal = read(path)
    curve = pd.read_csv(path.with_suffix(".csv"), float_precision="round_trip")
    if set(curve.sample_id) != set(dev_ids):
        raise ValueError(
            "Curve was not evaluated exclusively on registered development cases"
        )
    scores = []
    for m, g in curve.groupby("n_train", sort=True):
        if len(g) != len(dev_ids) or g.sample_id.duplicated().any():
            raise ValueError("Unpaired development curves")
        balanced = (g.core_rel + g.drop_rel).groupby(g.amplitude_bin).mean().mean()
        absolute = (g.core_rmse + g.drop_abs).mean()
        rec = proposal["scores"][str(m)]
        np.testing.assert_allclose(
            [balanced, absolute], [rec["balanced"], rec["absolute"]], rtol=2e-9
        )
        scores.append((balanced, absolute))
    moderate, full = scores[-2:]
    trigger = bool(full[0] <= 0.97 * moderate[0] and full[1] <= 1.10 * moderate[1])
    if trigger != proposal["trigger"]:
        raise ValueError("Expansion decision inconsistent with the registered curve")
    ns = sorted(curve.n_train.unique())
    a, b = [curve[curve.n_train == size].sort_values("sample_id") for size in ns[-2:]]
    if not np.array_equal(
        a[["sample_id", "group_id", "amplitude_bin"]],
        b[["sample_id", "group_id", "amplitude_bin"]],
    ):
        raise ValueError("Changed learning-curve stratum or geometry")
    labels, inverse = np.unique(a.group_id, return_inverse=True)
    group_draws = np.random.default_rng(7201).choice(
        len(labels), size=(5000, len(labels)), replace=True
    )
    multiplicity = np.zeros((5000, len(labels)), dtype="f8")
    np.add.at(multiplicity, (np.arange(5000)[:, None], group_draws), 1)
    case_weights = multiplicity[:, inverse]
    diff = (b.core_rel + b.drop_rel).to_numpy() - (a.core_rel + a.drop_rel).to_numpy()
    abs_diff = (b.core_rmse + b.drop_abs).to_numpy() - (
        a.core_rmse + a.drop_abs
    ).to_numpy()
    fractions = []
    for bin_id in np.unique(a.amplitude_bin):
        mask = a.amplitude_bin.to_numpy() == bin_id
        denominator = case_weights[:, mask].sum(axis=1)
        fractions.append(
            np.divide(
                case_weights[:, mask] @ diff[mask],
                denominator,
                out=np.full(5000, np.nan),
                where=denominator > 0,
            )
        )
    boot = np.mean(fractions, axis=0)
    valid = np.isfinite(boot)
    if valid.sum() != proposal["accepted_draws"]:
        raise ValueError("Different count of valid stratified whole-group draws")
    boot_abs = (case_weights[valid] @ abs_diff) / case_weights[valid].sum(axis=1)
    np.testing.assert_allclose(
        np.quantile(boot[valid], [0.025, 0.975]),
        proposal["delta_balanced_ci95"],
        rtol=1e-8,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        np.quantile(boot_abs, [0.025, 0.975]),
        proposal["delta_absolute_ci95"],
        rtol=1e-8,
        atol=2e-12,
    )
    return {
        "curve": path.name,
        "sizes": [int(v) for v in ns],
        "qualified_draws": int(valid.sum()),
        "last_two_balanced_ratio": full[0] / moderate[0],
        "last_two_absolute_ratio": full[1] / moderate[1],
        "meets_predeclared_expansion_condition": trigger,
    }


def verify():
    selection = read(REPORT / "selection.json")
    if selection["domain"] != "native" or selection["heldout_labels_opened"] != 0:
        raise ValueError("Unsealed native run")
    rows = {r["id"]: r for r in read(ROOT / selection["split_path"])["rows"]}
    all_runs = (
        selection["members"]
        + selection["adequacy"]
        + selection["learning_curve"]
        + selection.get("expansion", [])
    )
    unique = {m["checkpoint"]: m for m in all_runs}
    memo = {}
    records = []
    for m in unique.values():
        contract = read((ROOT / m["checkpoint"]).with_name("contract.json"))
        records.append(fields(contract, rows, selection["dev_ids"], m, memo))
    curves = [verify_curve(REPORT / "base_curve.json", selection["dev_ids"])]
    for m in selection.get("expansion", []):
        curves.append(
            verify_curve(
                REPORT / f"expanded_curve_{m['train_n']}.json", selection["dev_ids"]
            )
        )
    hashes = {
        (m["recipe"], m["seed"]): m["initial_sha256"] for m in selection["members"]
    }
    for (recipe, seed), fingerprint in hashes.items():
        if initial_fingerprint(recipe, seed) != fingerprint:
            raise ValueError(
                f"Initial weights do not match seed and recipe: {recipe}/{seed}"
            )
    schedules = {m["steps"]: m["metrics"]["dev"] for m in selection["adequacy"]}

    def gain(old, new):
        return (
            new["balanced"] <= 0.97 * old["balanced"]
            and new["absolute"] <= 1.10 * old["absolute"]
        )

    improve = gain(schedules[800], schedules[1600])
    if (3200 in schedules) != improve:
        raise ValueError("Native 3200-step screen decision differs from schedule")
    winner = 800
    for steps, v in sorted(schedules.items()):
        if steps > winner and gain(schedules[winner], v):
            winner = steps
    if winner != selection["updates"]:
        raise ValueError("Inconsistent native update budget")
    for seed in (42, 43, 44):
        if (
            len(
                {
                    m["initial_sha256"]
                    for m in selection["members"]
                    if m["seed"] == seed and m["recipe"] != "cnn_drop"
                }
            )
            != 1
        ):
            raise ValueError("Unpaired initializations")
    return {
        "training_only_pressure_files_read": len(memo),
        "audit_sources": "Native train arrays, fit contracts, development metrics and traces. No test outputs are read.",
        "distinct_fits_checked": len(records),
        "records": records,
        "registered_data_size_decisions": curves,
        "initializations_rebuilt_from_seed_and_recipe": len(hashes),
        "updates": winner,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    opts.output.write_text(
        json.dumps(verify(), allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
