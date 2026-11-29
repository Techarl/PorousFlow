"""Read sealed model predictions and references with their registered checksums."""

import json

import numpy as np
import pandas as pd
from g6_models import LABELS, PROTOCOL, REPORT, ROOT, SPLIT, sha, text_sha
from g6_models_train import contract_hash


def population(record):
    return (
        (record["split"] + "/" + record["family"])
        if record.get("parent_id")
        else record["split"]
    )


def verified_inputs():
    record = json.loads((REPORT / "evaluation.json").read_bytes())
    selection = REPORT / "selection.json"
    if text_sha(selection) != record["seal"]:
        raise ValueError("Model selection changed after evaluation")
    seal = json.loads(selection.read_bytes())
    contract = json.loads((REPORT / "train_contract.json").read_bytes())
    digest = contract_hash({k: v for k, v in contract.items() if k != "hash"})
    if (
        seal["contract"] != digest
        or digest != contract["hash"]
        or contract["split"] != text_sha(SPLIT)
        or seal["protocol"] != text_sha(PROTOCOL)
    ):
        raise ValueError("Data split or model protocol differs from the sealed study")
    if sha(REPORT / "rows.parquet") != record["table_sha256"]:
        raise ValueError("Evaluation rows changed")
    meta = {r["sample_id"]: r for r in json.loads(SPLIT.read_bytes())["rows"]}
    table = pd.read_parquet(REPORT / "rows.parquet")
    table["population"] = [population(meta[k]) for k in table.sample_id]
    table["material_parent"] = [meta[k].get("parent_id") for k in table.sample_id]
    return record, meta, table


def prediction(exports, model, seed):
    name = f"artifacts/g6_models/exports/{model}-{seed}.npz"
    if sha(ROOT / name) != exports[name]:
        raise ValueError(f"Prediction export changed: {name}")
    with np.load(ROOT / name, allow_pickle=False) as f:
        return f["sample_id"].tolist(), f["pressure" if model != "scalar" else "drop"]


def reference(record, key):
    path = LABELS / key / "fields.npz"
    if sha(path) != record["label_sha256"][key]:
        raise ValueError(f"Reference changed: {key}")
    with np.load(path, allow_pickle=False) as f:
        return f["pressure"], f["active"].astype(bool), f["solid"].astype(bool)
