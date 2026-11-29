"""Export verified benchmark fields, per-geometry metrics and model identity from a completed study."""

import argparse
import io
import json
from pathlib import Path

import h5py
import numpy as np
from g6_models import CFG, DOWN, REPORT, ROOT, UP, predict_masks, sha
from g6_result_data import prediction, reference, verified_inputs


class StudyExport:
    def __init__(self, model, seed):
        self.record, self.metadata, table = verified_inputs()
        self.rows = table[table.model.eq(model) & table.seed.eq(seed)].copy()
        if self.rows.empty:
            raise ValueError("Model/seed has no completed evaluation")
        name = f"artifacts/g6_models/exports/{model}-{seed}.npz"
        self.export_hash = self.record["export_sha256"][name]
        ids, self.pred = prediction(self.record["export_sha256"], model, seed)
        if len(ids) != len(set(ids)) or set(ids) != set(self.rows.sample_id):
            raise ValueError("Export and table sample identities disagree")
        self.index = {key: i for i, key in enumerate(ids)}
        seal = json.loads((REPORT / "selection.json").read_bytes())
        self.member = next(
            m for m in seal["members"] if m["model"] == model and m["seed"] == seed
        )
        self.model, self.seed = model, seed

    def case(self, key):
        i = self.index[key]
        p, active, solid = reference(self.record, key)
        observed = float(p[UP].mean(dtype=np.float64) - p[DOWN].mean(dtype=np.float64))
        predicted = self.pred[i]
        drop = (
            float(predicted)
            if self.model == "scalar"
            else float(
                predicted[UP].mean(dtype=np.float64)
                - predicted[DOWN].mean(dtype=np.float64)
            )
        )
        return {
            "pressure": p,
            "solid": solid,
            "active": active,
            "prediction": predicted,
            "reference_drop": observed,
            "predicted_drop": drop,
        }

    def verify_live(self, key):
        case = self.case(key)
        path = ROOT / self.member["checkpoint"]
        if sha(path) != self.member["weights_sha256"]:
            raise ValueError("Checkpoint bytes differ from the selected model")
        pred = predict_masks(path, [case["solid"]], "cpu")[0]
        return {
            "max_abs_difference": float(np.max(np.abs(pred - case["prediction"]))),
            "prediction": pred,
        }

    def csv(self, ids):
        return (
            self.rows.set_index("sample_id")
            .loc[ids]
            .reset_index()
            .to_csv(index=False)
            .encode("utf8")
        )

    def hdf(self, ids):
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Expected unique selected sample IDs")
        cases = [self.case(k) for k in ids]
        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f.attrs["model"] = self.model
            f.attrs["seed"] = self.seed
            f.attrs["weights_sha256"] = self.member["weights_sha256"]
            f.attrs["native_prediction_export_sha256"] = self.export_hash
            f.attrs["axis_order"] = "sample,x,y"
            f.attrs["pressure_unit"] = "lattice_pressure"
            f.attrs["gauge"] = "outlet tap fluid mean subtracted"
            f.attrs["taps_x_half_open"] = CFG["taps_x"]
            f.create_dataset("sample_id", data=ids, dtype=h5py.string_dtype())
            f.create_dataset(
                "reference_fields_sha256",
                data=[self.record["label_sha256"][k] for k in ids],
                dtype=h5py.string_dtype(),
            )
            for name in cases[0]:
                export_name = (
                    "scalar_prediction"
                    if name == "prediction" and self.model == "scalar"
                    else name
                )
                f.create_dataset(
                    export_name,
                    data=np.stack([c[name] for c in cases]),
                    compression="gzip",
                )
        return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--family")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    job = StudyExport(args.model, args.seed)
    rows = job.rows[job.rows.split == args.split]
    if args.family:
        rows = rows[rows.family == args.family]
    keys = rows.sample_id.tolist()
    fields = job.hdf(keys)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "fields.h5").write_bytes(fields)
    (args.out / "metrics.csv").write_bytes(job.csv(keys))
    print(args.model, args.seed, len(keys), "cases", len(fields), "HDF5 bytes")


if __name__ == "__main__":
    main()
