"""Export sealed pressure fields, geometric identities and device timings for independent scoring."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from g6_models import ROOT, json_save, sha, text_sha
from g6_models_train import contract_hash
from g7_gpu import gpu_job
from g7_models import RECIPES, Predictor
from g7_training_data import locations, read


def verify_confirmation(seal):
    """Verify the pre-confirmation choices without opening any confirmation field."""
    _, report, initial = locations("native")
    path = ROOT / "reports/g7_confirmation_lock.json"
    lock = json.loads(path.read_bytes())
    decision_path = report / "reference_sensitivity_decision.json"
    decision = json.loads(decision_path.read_bytes())
    split = ROOT / seal["split_path"]
    tag = "initial" if split == initial else "expanded"
    baseline_path = ROOT / "reports/g7_native_baselines" / tag / "fit.json"
    baseline = json.loads(baseline_path.read_bytes())
    primary_sha = text_sha(report / "selection.json")
    if (
        lock["schema"] != "g7-confirmation-v1"
        or lock["no_new_confirmation_labels_opened"] is not True
        or lock["primary_selection_sha256"] != primary_sha
        or lock["split_sha256"] != text_sha(split)
        or lock["split_sha256"] != seal["split_sha256"]
        or lock["baseline_fit_sha256"] != text_sha(baseline_path)
        or set(baseline["fit"]["training"]) != set(seal["train_ids"])
        or sha(ROOT / baseline["weights"]) != baseline["weights_sha256"]
        or lock["sensitivity_decision_sha256"] != text_sha(decision_path)
        or decision["selection_sha256"] != primary_sha
        or decision["test_opened"] is not False
    ):
        raise ValueError(
            "The native confirmation lock does not match the fitted artifacts"
        )
    if decision["trigger"]:
        paired_path = report.parent / "reference_sensitivity/selection.json"
        paired = json.loads(paired_path.read_bytes())
        if (
            lock["refined_training_selection_sha256"] != text_sha(paired_path)
            or paired["decision_sha256"] != text_sha(decision_path)
            or paired["split_sha256"] != seal["split_sha256"]
            or paired["heldout_fields_read"] != 0
        ):
            raise ValueError("The paired mesh-sensitive fits are not sealed")
    elif lock["refined_training_selection_sha256"] is not None:
        raise ValueError("Unexpected refined fit registration")
    return text_sha(path)


def verify(domain):
    _base, report, split = locations(domain)
    seal = json.loads((report / "selection.json").read_bytes())
    if seal.get("split_path"):
        split = ROOT / seal["split_path"]
    if (
        seal["domain"] != domain
        or seal["split_sha256"] != text_sha(split)
        or seal["heldout_labels_opened"] != 0
    ):
        raise ValueError("Invalid fitting receipt")
    kwargs = {"split_path": split} if domain == "native" else {}
    refs = {role: read(domain, {role}, **kwargs) for role in ("train", "dev")}
    for role, rows in refs.items():
        if seal[role + "_ids"] != [r["sample_id"] for r in rows.records]:
            raise ValueError("Registration membership changed: " + role)
    expected = {(r, s) for r in RECIPES for s in (42, 43, 44)}
    members = seal["members"]
    if (
        len(members) != len(expected)
        or {(m["recipe"], m["seed"]) for m in members} != expected
    ):
        raise ValueError("Incomplete member panel")
    for m in members:
        file = ROOT / m["checkpoint"]
        contract = json.loads(file.with_name("contract.json").read_bytes())
        if (
            m["weights_sha256"] != sha(file)
            or contract_hash(contract) != m["contract_hash"]
        ):
            raise ValueError("Changed training receipt or checkpoint")
        for role, rows in refs.items():
            if contract[role] != {
                r["sample_id"]: r["fields_sha256"] for r in rows.records
            }:
                raise ValueError("Changed label hash")
    return seal, refs


def main(domain):
    root, report, split = locations(domain)
    seal, data = verify(domain)
    confirmation = (
        {"confirmation_sha256": verify_confirmation(seal)} if domain == "native" else {}
    )
    if seal.get("split_path"):
        split = ROOT / seal["split_path"]
    roles = sorted({r["split"] for r in json.loads(split.read_bytes())["rows"]})
    for role in roles:
        if role not in data:
            kwargs = {"split_path": split} if domain == "native" else {}
            data[role] = read(domain, {role}, **kwargs)
    out = root / "exports"
    out.mkdir(exist_ok=True, parents=True)
    hashes, costs = {}, []
    with torch.inference_mode():
        for m in seal["members"]:
            checkpoint = torch.load(
                ROOT / m["checkpoint"], map_location="cpu", weights_only=True
            )
            if checkpoint["contract_hash"] != m["contract_hash"]:
                raise ValueError("Checkpoint and fit contract disagree")
            net = Predictor(m["recipe"], checkpoint["height"]).cuda().eval()
            net.load_state_dict(checkpoint["state"])
            for role, d in data.items():
                if d.records:
                    p = torch.cat(
                        [
                            (net(x.cuda()) * checkpoint["scale"]).cpu()
                            for x in d.x.split(8)
                        ]
                    ).numpy()
                else:
                    p = np.empty((0, net.fix.width, net.fix.height), dtype="f4")
                file = out / f"{m['recipe']}-{m['seed']}-{role}.npz"
                tmp = file.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    pressure=p,
                    sample_id=np.array([r["sample_id"] for r in d.records]),
                )
                tmp.replace(file)
                hashes[file.relative_to(ROOT).as_posix()] = sha(file)
            x = data["dev"].x[:1].cuda()
            for _ in range(20):
                net.fix.drop(net(x) * checkpoint["scale"])
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(100):
                net.fix.drop(net(x) * checkpoint["scale"])
            torch.cuda.synchronize()
            costs.append(
                {
                    "recipe": m["recipe"],
                    "seed": m["seed"],
                    "ms_per_forward_and_drop": 10 * (time.perf_counter() - t),
                }
            )
    json_save(
        report / "evaluation.json",
        {
            "domain": domain,
            **confirmation,
            "selection_sha256": text_sha(report / "selection.json"),
            "export_sha256": hashes,
            "inference_costs": costs,
            "inference_device": torch.cuda.get_device_name(),
            "labels": {
                k: {r["sample_id"]: r["fields_sha256"] for r in d.records}
                for k, d in data.items()
            },
            "failed": {k: d.failed for k, d in data.items()},
            "evaluation_code_sha256": text_sha(Path(__file__)),
            "pressure_dimensions": "sample,x,y",
            "unit": "common lattice pressure",
            "held_out_development_role": domain == "g6_diagnostic",
        },
    )
    print("Exported", len(hashes), "population/member files", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["g6_diagnostic", "native"])
    domain = p.parse_args().domain
    with gpu_job("export-" + domain):
        main(domain)
