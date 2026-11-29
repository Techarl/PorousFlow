"""Seal train-only decisions and numerical targets before the first native confirmation evaluation."""

import argparse
import json
from datetime import datetime

from g7_native_data import ROOT, digest, document, selected_split

LOCK = ROOT / "reports/g7_confirmation_lock.json"


def evidence():
    primary = ROOT / "reports/g7_models/native/selection.json"
    seal = document(primary)
    split = selected_split(seal, "data/metadata/g7_split.json")
    if seal["heldout_labels_opened"] != 0:
        raise ValueError("Unexpected primary access state")
    rows = document(split)["rows"]
    by_id = {r["sample_id"]: r["split"] for r in rows}
    expected = {
        (m, s)
        for m in (
            "fill_full",
            "fill_core",
            "fill_drop",
            "fill_mixed",
            "sdf_drop",
            "cnn_drop",
        )
        for s in (42, 43, 44)
    }
    if {(m["recipe"], m["seed"]) for m in seal["members"]} != expected or len(
        seal["members"]
    ) != len(expected):
        raise ValueError("Incomplete primary panel")
    fits = []
    for file in (ROOT / "reports/g7_native_baselines").glob("*/fit.json"):
        rec = document(file)
        if (
            set(rec["fit"]["training"]) == set(seal["train_ids"])
            and set(rec["fit"]["development"]) == set(seal["dev_ids"])
            and rec["fit"]["split_sha256_lf"] == digest(split, text=True)
        ):
            if digest(ROOT / rec["weights"]) != rec["weights_sha256"]:
                raise ValueError("Changed baseline weights")
            fits.append(file)
    if len(fits) != 1:
        raise ValueError("Expected a single compatible frozen baseline")
    for role in ("train", "dev"):
        if any(by_id[k] != role for k in seal[role + "_ids"]):
            raise ValueError("Development membership leak")
    for m in seal["members"]:
        if digest(ROOT / m["checkpoint"]) != m["weights_sha256"]:
            raise ValueError("Changed primary model")
    decpath = primary.parent / "reference_sensitivity_decision.json"
    d = document(decpath)
    ref = ROOT / d["x4_fit_receipt_path"]
    if (
        d["selection_sha256"] != digest(primary, text=True)
        or d["x4_fit_receipt_sha256"] != digest(ref, text=True)
        or any(r["split"] not in ("train", "dev") for r in document(ref)["rows"])
        or d["test_opened"]
    ):
        raise ValueError("Invalid train/development-only reference decision")
    companion = None
    if d["trigger"]:
        comp = ROOT / "reports/g7_models/reference_sensitivity/selection.json"
        x = document(comp)
        if (
            x["split_sha256"] != digest(split, text=True)
            or x["decision_sha256"] != digest(decpath, text=True)
            or x["x4_fit_receipt_sha256"] != digest(ref, text=True)
        ):
            raise ValueError("Companion selection no longer matches development inputs")
        pairs = {(m["target_factor"], m["recipe"], m["seed"]) for m in x["members"]}
        if pairs != {
            (f, r, s)
            for f in (2, 4)
            for r in ("fill_drop", "fill_mixed", "sdf_drop")
            for s in (42, 43, 44)
        }:
            raise ValueError("Incomplete paired mesh refits")
        for m in x["members"]:
            if digest(ROOT / m["checkpoint"]) != m["weights_sha256"]:
                raise ValueError("Changed matched-reference fit")
        companion = digest(comp, text=True)
    return dict(
        schema="g7-confirmation-v1",
        primary_selection_sha256=digest(primary, text=True),
        split_path=split.relative_to(ROOT).as_posix(),
        split_sha256=digest(split, text=True),
        baseline_fit_path=fits[0].relative_to(ROOT).as_posix(),
        baseline_fit_sha256=digest(fits[0], text=True),
        sensitivity_decision_sha256=digest(decpath, text=True),
        refined_training_selection_sha256=companion,
        qualified_train=len(seal["train_ids"]),
        qualified_dev=len(seal["dev_ids"]),
        assigned_confirmation={
            role: sum(v == role for v in by_id.values())
            for role in sorted(set(by_id.values()) - {"train", "dev"})
        },
        no_new_confirmation_labels_opened=True,
        scope="All fitting decisions used only training and development fields. Numerical workers could solve and verify frozen inputs. Historical G6 and the two real parents are development evidence.",
    )


def main(verify):
    expected = evidence()
    if LOCK.is_file():
        saved = document(LOCK)
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError("Confirmation lock inputs changed")
        print("Verified", digest(LOCK, text=True))
        return
    if verify or (ROOT / "reports/g7_models/native/evaluation.json").exists():
        raise ValueError("Missing original confirmation lock")
    with LOCK.open("x", encoding="utf8") as file:
        json.dump(
            dict(**expected, sealed_at=datetime.now().astimezone().isoformat()),
            file,
            indent=2,
            allow_nan=False,
        )
        file.write("\n")
    print("Sealed", digest(LOCK, text=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args().verify)
