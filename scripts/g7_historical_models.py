"""Reevaluate frozen G6 best checkpoints and train-only comparators across the historical benchmark."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from g6_models import (
    LABELS,
    REPORT,
    ROOT,
    SPLIT,
    feature_tensor,
    load_predictor,
    sha,
    text_sha,
)
from g6_models_evaluate import verify_seal
from g7_scoring import Case, Fixture, SimpleFits, port_active, score, summarized
from g7_amplitude_shape import AmplitudeShape
from threadpoolctl import threadpool_limits

OUT = ROOT / "reports/g7_historical"
FIX = Fixture(32, (4, 36), (1, 3), (37, 39), 32e-6)


def read_case(row):
    folder = LABELS / row["sample_id"]
    result = json.loads((folder / "result.json").read_bytes())
    fields = folder / "fields.npz"
    if result["status"] != "passed" or sha(fields) != result["fields_sha256"]:
        raise ValueError(f"Unverified G6 reference {fields}")
    with np.load(fields, allow_pickle=False) as f:
        p = f["pressure"]
        solid = f["solid"]
        active = port_active(solid, diagonals=True)
        np.testing.assert_array_equal(active, f["active"])
        # Area per unit depth in historical lattice units. Measured upstream tap-plane integral of velocity.
        q = f["velocity"][slice(*FIX.inlet_tap), :, 0].sum(axis=1).mean()
    if not np.isfinite(q) or q <= 0:
        raise ValueError("Invalid upstream volumetric flux")
    if row.get("parent_id"):
        row = {**row, "split": "real_dev/" + row["family"]}
    return Case(row, solid, active, p, float(q))


def checkpoint_rows(seal, cases, fit):
    x = torch.stack([feature_tensor(c.solid) for c in cases])
    result = []
    for spec in seal["members"]:
        path = ROOT / spec["checkpoint"]
        if sha(path) != spec["weights_sha256"]:
            raise ValueError("Changed G6 checkpoint")
        model, scale = load_predictor(path, "cpu")
        with torch.inference_mode():
            pred = torch.cat([model(batch) * scale for batch in x.split(8)]).numpy()
        result.extend(
            score(c, p, spec["model"], spec["seed"], fit)
            for c, p in zip(cases, pred, strict=True)
        )
    return result


def main():
    t = time.perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    seal = json.loads((REPORT / "selection.json").read_bytes())
    contract = json.loads((REPORT / "train_contract.json").read_bytes())
    verify_seal(seal, contract)
    torch.set_num_threads(2)
    cases = [read_case(row) for row in json.loads(SPLIT.read_bytes())["rows"]]
    train = [c for c in cases if c.meta["split"] == "train"]
    fit = SimpleFits(train, FIX)
    rows = checkpoint_rows(seal, cases, fit)
    rows.extend(
        score(c, fit.predict(name, c), name, 0, fit)
        for name in SimpleFits.names
        for c in cases
    )
    shape_model = AmplitudeShape(train, fit)
    rows.extend(
        score(c, shape_model.predict(c), "geometry_amplitude_pod", 0, fit)
        for c in cases
    )
    df = pd.DataFrame(rows)
    expected = {c.meta["sample_id"] for c in cases}
    if any(set(s.sample_id) != expected for _, s in df.groupby(["model", "seed"])):
        raise ValueError("Incomplete member panel")
    np.testing.assert_allclose(df[df.model == "zero"].core_rel, 1, rtol=1e-12)
    df.to_parquet(OUT / "rows.parquet", index=False)
    sums = summarized(df)
    sums.to_csv(OUT / "summary.csv", index=False)
    tx = df[(df.split == "train") & (df.model == "zero")]
    dev = df[(df.split == "dev") & (df.model == "zero")]
    cols = [
        "sample_id",
        "group_id",
        "split",
        "family",
        "porosity",
        "widest_path_clearance_px",
        "drop_true",
        "q_actual",
        "q_imposed",
        "R_true",
        "amplitude_bin",
        "porosity_bin",
        "throat_bin",
    ]
    df[df.model == "zero"][cols].to_csv(OUT / "hydraulic_readouts.csv", index=False)
    train_ids = {c.meta["sample_id"] for c in train}
    if train_ids != set(contract["data"]["train"]):
        raise ValueError("Wrong baseline training set")
    receipt = {
        "scope": "Archived G6 pilot only. All old test groups are now historical diagnostics.",
        "implementation_sha256_lf": {
            n: text_sha(Path(__file__).with_name(n))
            for n in (
                "g7_scoring.py",
                "g7_historical_models.py",
                "g7_amplitude_shape.py",
            )
        },
        "historical_selection_sha256_lf": text_sha(REPORT / "selection.json"),
        "data_split_sha256_lf": text_sha(SPLIT),
        "train_digest": contract["hash"],
        "train_n": len(train),
        "dev_n": len(dev),
        "models": len(seal["members"]),
        "simple_fits": fit.record(),
        "sample_rows": len(df),
        "train_max_min_drop_ratio": tx.drop_true.max() / tx.drop_true.min(),
        "train_top_13_squared_drop_share": tx.drop_true.nlargest(13).pow(2).sum()
        / tx.drop_true.pow(2).sum(),
        "artifact_sha256": {
            name: sha(OUT / name)
            for name in ("rows.parquet", "summary.csv", "hydraulic_readouts.csv")
        },
        "cpu_wall_seconds": time.perf_counter() - t,
        "no_gpu_jobs": True,
        "flux_definition": "Mean of the two upstream tap sections of sum_y(u_x), unit depth and dx=1 in G6 lattice units; Q_imposed=32e-6. Downstream comparison of measured flux is in the G6 native archive. R_pred uses only imposed Q.",
        "throat_bins": "Tied values enter the lower bin; a tied training-quantile edge can produce an empty middle bin.",
    }
    (OUT / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        len(df),
        len(sums),
        "rows; pilot training drop range",
        receipt["train_max_min_drop_ratio"],
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
