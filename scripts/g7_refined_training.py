"""Matched native x2 and x4 refits under the preregistered development-only sensitivity trigger."""

import argparse
import json

import numpy as np
import torch
from g6_models import ROOT, json_save, sha, text_sha
from g6_models_train import Rows
from g7_export_models import verify_confirmation
from g7_gpu import gpu_job
from g7_models import Fixture, Predictor
from g7_native_data import read_case
from g7_train import train_member
from g7_training_data import compact, locations, read

REPORT = ROOT / "reports/g7_models/reference_sensitivity"
RUNS = ROOT / "artifacts/g7_models/reference_sensitivity"
PRIMARY = ("fill_drop", "sdf_drop", "fill_mixed")


def document(p):
    return json.loads(p.read_bytes())


def paired_fit(source, role, receipt):
    x2 = read("native", {role}, split_path=source)
    manifest = document(receipt)
    if manifest["split_sha256_lf"] != text_sha(source):
        raise ValueError("Refined receipt geometry allocation differs")
    by_id = {row["sample_id"]: row for row in manifest["rows"]}
    ids, four, pressure, failed = [], [], [], list(x2.failed)
    for i, r in enumerate(x2.records):
        key = r["sample_id"]
        frozen = by_id[key]["levels"]
        if frozen["2"]["fields_sha256"] != r["fields_sha256"]:
            raise ValueError("Coarse label differs from the paired receipt")
        folder = ROOT / frozen["4"]["folder"]
        res = document(folder / "result.json")
        if res["status"] != frozen["4"]["status"] or res.get("fields_sha256") != frozen[
            "4"
        ].get("fields_sha256"):
            raise ValueError("Refined label differs from the paired receipt")
        if res["status"] != "passed":
            failed.append({"sample_id": key, "x4_status": res["status"]})
            continue
        if tuple(res["grid_xy"]) != (640, 512):
            raise ValueError(f"Wrong refinement level {folder}")
        case = read_case(r, folder)
        if not np.array_equal(case.active, x2.active[i].numpy()):
            raise ValueError(f"Different pressure domains on fixed shape {key}")
        ids.append(i)
        four.append({**r, "fields_sha256": res["fields_sha256"], "factor": 4})
        pressure.append(torch.from_numpy(case.pressure.astype("f4")))
    two = compact(x2, ids)
    two.failed = failed
    return two, Rows(four, failed, two.x, torch.stack(pressure), two.active)


def decision():
    _, root, _ = locations("native")
    sel = root / "selection.json"
    chosen = document(sel)
    info = root / "reference_sensitivity_decision.json"
    opts = document(info)
    receipt = (ROOT / opts["x4_fit_receipt_path"]).resolve()
    if (
        opts["trigger"] is not True
        or opts["selection_sha256"] != text_sha(sel)
        or receipt.parent != ROOT / "reports"
        or not receipt.name.startswith("g7_reference_refined_fit")
        or opts["x4_fit_receipt_sha256"] != text_sha(receipt)
    ):
        raise ValueError("Active dev-only decision and sealed fit receipt required")
    return chosen, ROOT / chosen["split_path"], receipt, info


def train():
    base, source, receipt, trigger = decision()
    train = paired_fit(source, "train", receipt)
    dev = paired_fit(source, "dev", receipt)
    jobs = []
    for target, tr, dv in zip((2, 4), train, dev, strict=True):
        for seed in (42, 43, 44):
            for recipe in PRIMARY:
                old = next(
                    (
                        m
                        for m in base["members"]
                        if m["seed"] == seed and m["recipe"] == recipe
                    ),
                    None,
                )
                if (
                    target == 2
                    and old
                    and base["train_ids"] == [r["sample_id"] for r in tr.records]
                    and base["dev_ids"] == [r["sample_id"] for r in dv.records]
                ):
                    contract = document(
                        (ROOT / old["checkpoint"]).with_name("contract.json")
                    )
                    identical = all(
                        contract[k]
                        == {r["sample_id"]: r["fields_sha256"] for r in d.records}
                        for k, d in [("train", tr), ("dev", dv)]
                    )
                else:
                    identical = False
                if identical:
                    m = old
                else:
                    m = train_member(
                        "native",
                        tr,
                        dv,
                        recipe,
                        seed,
                        base["updates"],
                        f"sensitivity-x{target}-{recipe}-{seed}",
                        8,
                        split_path=source,
                    )
                jobs.append(
                    {
                        **{k: v for k, v in m.items() if k != "trace"},
                        "target_factor": target,
                        "reused_primary_fit": identical,
                    }
                )
    for seed in (42, 43, 44):
        selected = [m for m in jobs if m["seed"] == seed]
        if len(selected) != 6 or len({m["initial_sha256"] for m in selected}) != 1:
            raise ValueError("Unequal initialization in the matched reference comparison")
    json_save(
        REPORT / "selection.json",
        {
            "split_path": base["split_path"],
            "split_sha256": text_sha(source),
            "members": jobs,
            "decision_sha256": text_sha(trigger),
            "x4_fit_receipt_sha256": text_sha(receipt),
            "updates": base["updates"],
            "common_train": [r["sample_id"] for r in train[0].records],
            "common_dev": [r["sample_id"] for r in dev[0].records],
            "failed": train[0].failed + dev[0].failed,
            "heldout_fields_read": 0,
        },
    )


def export():
    base, source, receipt, trigger = decision()
    confirmation = verify_confirmation(base)
    reg = REPORT / "selection.json"
    sel = document(reg)
    if (
        sel["split_sha256"] != text_sha(source)
        or sel["decision_sha256"] != text_sha(trigger)
        or sel["x4_fit_receipt_sha256"] != text_sha(receipt)
    ):
        raise ValueError("Refined comparison changed after selection")
    fix = Fixture(128)
    roles = {}
    for r in document(source)["rows"]:
        p = ROOT / r["mask_path"]
        if sha(p) != r["mask_sha256"]:
            raise ValueError("Changed geometry")
        solid = np.pad(np.load(p), ((fix.core.start, fix.core.start), (0, 0)))
        roles.setdefault(r["split"], []).append((r["sample_id"], fix.features(solid)))
    out = RUNS / "exports"
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    with torch.inference_mode():
        for m in sel["members"]:
            path = ROOT / m["checkpoint"]
            if sha(path) != m["weights_sha256"]:
                raise ValueError("Changed checkpoint")
            ck = torch.load(path, map_location="cpu", weights_only=True)
            model = Predictor(m["recipe"], fix.height).cuda().eval()
            model.load_state_dict(ck["state"])
            for role, items in roles.items():
                x = torch.stack([t for _, t in items])
                pred = torch.cat(
                    [(model(v.cuda()) * ck["scale"]).cpu() for v in x.split(8)]
                ).numpy()
                f = out / f"x{m['target_factor']}-{m['recipe']}-{m['seed']}-{role}.npz"
                np.savez_compressed(
                    f, sample_id=np.array([k for k, _ in items]), pressure=pred
                )
                files[f.relative_to(ROOT).as_posix()] = sha(f)
    json_save(
        REPORT / "evaluation.json",
        {
            "selection_sha256": text_sha(reg),
            "confirmation_sha256": confirmation,
            "export_sha256": files,
            "scope": "Geometry-only exports for every assigned role. Evaluation joins qualified matched references independently.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "export"])
    stage = p.parse_args().stage
    with gpu_job("native-reference-sensitivity-" + stage):
        train() if stage == "train" else export()
