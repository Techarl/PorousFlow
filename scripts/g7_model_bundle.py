"""Package and restore sealed G7 neural checkpoints, predictions, fit traces and GPU job ledgers."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from g6_models import ROOT, json_save, sha, text_sha
from g6_models_train import contract_hash
from g7_export_models import verify_confirmation
from g7_training_data import locations

RELEASE = ROOT / "data/releases/g7"
SIZES = 40 * 1024**2
DOMAINS = ("g6_diagnostic", "native")


def inspect(domain):
    _run, rep, _ = locations(domain)
    seal = json.loads((rep / "selection.json").read_bytes())
    evalrec = json.loads((rep / "evaluation.json").read_bytes())
    if evalrec["selection_sha256"] != text_sha(rep / "selection.json"):
        raise ValueError("Wrong selection for prediction exports")
    entries = {}

    def add(p, digest=None):
        key = p.relative_to(ROOT).as_posix()
        actual = sha(p)
        if digest is not None and actual != digest:
            raise ValueError(f"Corrupted artifact {key}")
        entries[key] = {"bytes": p.stat().st_size, "sha256": actual}

    def add_member(m):
        p = ROOT / m["checkpoint"]
        add(p, m["weights_sha256"])
        contract = p.with_name("contract.json")
        if contract_hash(json.loads(contract.read_bytes())) != m["contract_hash"]:
            raise ValueError(f"Corrupt contract {contract}")
        add(contract)
        done = p.with_name("finished.json")
        r = json.loads(done.read_bytes())
        if (
            m["weights_sha256"] != r["weights_sha256"]
            or m["contract_hash"] != r["contract_hash"]
        ):
            raise ValueError(f"Corrupt fit log {done}")
        add(done)

    for m in [
        *seal["members"],
        *seal["learning_curve"],
        *seal["adequacy"],
        *seal.get("expansion", []),
    ]:
        add_member(m)
    if domain == "native":
        if evalrec["confirmation_sha256"] != verify_confirmation(seal):
            raise ValueError("Native exports have a different confirmation lock")
        repeat = json.loads((rep / "curve_replication/fit.json").read_bytes())
        if repeat["selection_sha256"] != text_sha(rep / "selection.json"):
            raise ValueError("Training-size replication used a different final panel")
        for m in repeat["members"]:
            add_member(m)
        precision = json.loads((rep / "precision/receipt.json").read_bytes())
        if (
            precision["primary_export_receipt_sha256"]
            != text_sha(rep / "evaluation.json")
            or precision["confirmation_sha256"] != evalrec["confirmation_sha256"]
        ):
            raise ValueError("Precision companion refers to a different primary export")
        for p, digest in precision["extra_export_sha256"].items():
            add(ROOT / p, digest)
        deployment = json.loads((rep / "precision/deployment.json").read_bytes())
        if deployment["precision_receipt_sha256"] != text_sha(
            rep / "precision/receipt.json"
        ):
            raise ValueError(
                "CLI precision checks used a different precision companion"
            )
        for p, digest in deployment["cli_export_sha256"].items():
            add(ROOT / p, digest)
    for p, digest in evalrec["export_sha256"].items():
        add(ROOT / p, digest)
    dev_only = rep / "development_exports.json"
    if dev_only.is_file():
        dev = json.loads(dev_only.read_bytes())
        if dev["selection_sha256"] != evalrec["selection_sha256"]:
            raise ValueError("Development and final exports used different selections")
        for p, digest in dev["export_sha256"].items():
            add(ROOT / p, digest)
    decision = rep / "reference_sensitivity_decision.json"
    if decision.is_file() and json.loads(decision.read_bytes())["trigger"]:
        registry = ROOT / "reports/g7_models/reference_sensitivity"
        reference_seal = json.loads((registry / "selection.json").read_bytes())
        exports = json.loads((registry / "evaluation.json").read_bytes())
        if (
            reference_seal["decision_sha256"] != text_sha(decision)
            or exports["selection_sha256"] != text_sha(registry / "selection.json")
            or exports["confirmation_sha256"] != evalrec["confirmation_sha256"]
        ):
            raise ValueError("Refined comparison changed after selection")
        for m in reference_seal["members"]:
            add_member(m)
        for p, digest in exports["export_sha256"].items():
            add(ROOT / p, digest)
    ledger = ROOT / "artifacts/g7_models/gpu_jobs"
    for p in ledger.glob("*.json"):
        rec = json.loads(p.read_bytes())
        if rec["stage"].startswith(("supplement-", "side-g7plus-", "reference-kinetic-")):
            continue
        belong = (
            ("native" in rec["stage"])
            if domain == "native"
            else ("native" not in rec["stage"])
        )
        if belong:
            if rec["status"] == "running":
                raise ValueError("GPU job still open")
            add(p)
    if domain == "g6_diagnostic":
        for m in json.loads((ROOT / "reports/g7_models/adequacy.json").read_bytes())[
            "runs"
        ]:
            if m["epochs_run"] != 100:
                p = ROOT / m["checkpoint"]
                add(p, m["weights_sha256"])
                add(p.with_name("finished.json"))
    return entries


def pack(domain):
    source = inspect(domain)
    groups = [[]]
    total = 0
    for key, rec in sorted(source.items()):
        if rec["bytes"] > SIZES:
            raise ValueError(f"Member requires internal splitting: {key}")
        if total + rec["bytes"] > SIZES:
            groups.append([])
            total = 0
        groups[-1].append(key)
        total += rec["bytes"]
    dest = RELEASE / ("models_" + domain)
    dest.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, keys in enumerate(groups, 1):
        path = dest / f"part-{i:02d}.zip"
        temp = path.with_suffix(".tmp")
        with zipfile.ZipFile(temp, "w") as z:
            for k in keys:
                info = zipfile.ZipInfo(k, (2000, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, (ROOT / k).read_bytes())
        digest = sha(temp)
        if path.exists() and sha(path) != digest:
            temp.unlink()
            raise ValueError(f"Changed release {path}")
        if temp.stat().st_size >= 45 * 1024**2:
            raise ValueError("Overlarge release part")
        temp.replace(path)
        parts.append(
            {
                "archive": path.name,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "members": keys,
            }
        )
    index = {
        "schema": "g7-sealed-neural-bundle-v1",
        "domain": domain,
        "parts": parts,
        "files": source,
    }
    idx = dest / "index.json"
    if idx.is_file() and json.loads(idx.read_bytes()) != index:
        raise ValueError("Conflicting release index")
    json_save(idx, index)
    print(
        domain,
        len(parts),
        "parts",
        len(source),
        "files",
        sum(p["bytes"] for p in parts),
        "bytes",
    )


def restore(domain, root):
    dest = RELEASE / ("models_" + domain)
    index = json.loads((dest / "index.json").read_bytes())
    allowed = (root / "artifacts/g7_models").resolve()
    seen = set()
    added = 0
    for part in index["parts"]:
        path = dest / part["archive"]
        if (
            path.parent != dest
            or part["bytes"] != path.stat().st_size
            or part["sha256"] != sha(path)
        ):
            raise ValueError("Wrong release archive")
        with zipfile.ZipFile(path) as z:
            if z.namelist() != part["members"] or len(z.namelist()) != len(
                set(z.namelist())
            ):
                raise ValueError("Archive members differ from index")
            for name in z.namelist():
                rel = PurePosixPath(name)
                file = (root / name).resolve()
                if (
                    not file.is_relative_to(allowed)
                    or ".." in rel.parts
                    or ":" in name
                    or chr(92) in name
                    or name in seen
                ):
                    raise ValueError("Invalid artifact path")
                seen.add(name)
                rec = index["files"][name]
                if file.exists():
                    if (
                        sha(file) != rec["sha256"]
                        or file.stat().st_size != rec["bytes"]
                    ):
                        raise ValueError(f"Conflicting local artifact {file}")
                    continue
                data = z.read(name)
                file.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=file.parent, delete=False
                ) as handle:
                    temp = Path(handle.name)
                    handle.write(data)
                try:
                    if (
                        sha(temp) != rec["sha256"]
                        or temp.stat().st_size != rec["bytes"]
                    ):
                        raise ValueError("Wrong member content")
                    try:
                        os.link(temp, file)
                    except FileExistsError:
                        if sha(file) != rec["sha256"]:
                            raise
                    added += 1
                finally:
                    temp.unlink(missing_ok=True)
    if seen != set(index["files"]):
        raise ValueError("Missing indexed members")
    print(domain, added, "restored;", len(seen), "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["pack", "restore"])
    cli.add_argument("domain", choices=[*DOMAINS, "all"])
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    for d in DOMAINS if args.domain == "all" else [args.domain]:
        pack(d) if args.action == "pack" else restore(d, args.root)
