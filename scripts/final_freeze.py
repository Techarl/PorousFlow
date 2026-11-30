"""Freeze and verify the presentation bundle and its archived research inputs."""

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "final_presentation" / "freeze.json"
BASE = "b91f54f"
SEEDS = {42, 43, 44}
DOMAINS = {"smooth": 100, "rough": 57}
COHORTS = {
    "internal": 675,
    "dev": 675,
    "external_all": 700,
    "external_unseen": 684,
    "external_seen": 16,
    "foam_all": 400,
    "foam_unseen": 392,
    "foam_seen": 8,
    "carbon_all": 300,
    "carbon_unseen": 292,
    "carbon_seen": 8,
}


def rows(path):
    with path.open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pressure_membership():
    for prefix, control in [("", "smooth_fill"), ("init_matched_", "smooth_matched")]:
        folder = REPORTS / "final_a"
        table = rows(folder / (prefix + "seed_metrics.csv"))
        expected = set(itertools.product(SEEDS, DOMAINS, [control, "combined_fill"]))
        actual = {(int(r["seed"]), r["domain"], r["model"]) for r in table}
        check(
            len(table) == len(expected) and actual == expected, "Incomplete A metrics"
        )
        check(all(int(r["n"]) == DOMAINS[r["domain"]] for r in table), "A domain size")
        verified = rows(folder / (prefix + "cpu_replay.csv"))
        expected_replays = [control] if prefix else [control, "combined_fill"]
        ids = {(int(r["seed"]), r["domain"], r["model"]) for r in verified}
        check(
            ids == set(itertools.product(SEEDS, DOMAINS, expected_replays)),
            "Missing A CPU replay",
        )
        check(
            len(ids) == len(verified)
            and all(int(r["checked_rows"]) == DOMAINS[r["domain"]] for r in verified),
            "A CPU row count",
        )
        receipt = json.loads((folder / (prefix + "gpu_receipt.json")).read_bytes())
        check(
            receipt["status"] == "complete" and receipt["exit_code"] == 0, "A receipt"
        )


def permeability_membership():
    table = rows(REPORTS / "final_b/cohort_metrics.csv")
    models = {
        f"{model}_{target}"
        for model in ("porosity_ridge", "geometry_ridge", "lightgbm")
        for target in ("raw", "log")
    }
    models.update(["small_cnn_raw", "resnet18_raw", "vgg19_control_raw"])
    expected = set(itertools.product(models, COHORTS))
    actual = {(r["model"], r["cohort"]) for r in table}
    check(actual == expected and len(table) == len(expected), "Incomplete B comparison")
    check(all(int(r["n"]) == COHORTS[r["cohort"]] for r in table), "B cohort size")
    replay = json.loads(
        (REPORTS / "final_b/internal_checkpoint_replay.json").read_bytes()
    )
    check(
        replay["instances"] == replay["within_tolerance"] == 9 * 675,
        "B internal weight replay",
    )
    audit = json.loads((REPORTS / "final_audit/geometry.json").read_bytes())
    check(
        audit["pressure"]["cross_role_pairs"] == 0, "A geometry crosses official split"
    )
    b = audit["permeability"]
    check(
        b["synthetic_involved_near_pairs"] == 0
        and b["external_near_pairs"] == 0
        and b["distinct_external_parents"] == 2
        and b["exact_prior_external"] == 16,
        "B geometry identities",
    )


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def snapshot():
    pressure_membership()
    permeability_membership()
    dirs = [
        REPORTS / name
        for name in ("final_a", "final_audit", "final_b", "final_presentation")
    ]
    files = set(ROOT.glob("scripts/final_*.py"))
    for folder in dirs:
        files.update(p for p in folder.rglob("*") if p.is_file() and p != OUT)
    for fig in (
        "permeability_models",
        "permeability_transfer",
        "pressure_example",
        "pressure_matched_initialization",
        "pressure_three_seeds",
    ):
        for ext in ("pdf", "png"):
            check(
                OUT.parent / "figures" / f"{fig}.{ext}" in files, f"Missing {fig}.{ext}"
            )
    check(
        {
            OUT.parent / "README.md",
            OUT.parent / "REPRODUCE.md",
            REPORTS / "final_a" / "README.md",
            REPORTS / "final_b" / "README.md",
            REPORTS / "final_audit" / "README.md",
            REPORTS / "final_audit/verification.json",
        }
        <= files,
        "Missing final documentation or audit",
    )
    # Validate baseline file identities using Git's blob bytes, independent of checkout EOL.
    frozen = rows(REPORTS / "final_audit/frozen_files.csv")
    tracked = [r for r in frozen if r["git_object"]]
    check(bool(tracked), "Missing baseline inventory")
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", BASE], cwd=ROOT, text=True
    ).splitlines()
    check(
        not (set(changed) & {r["path"] for r in tracked}),
        "Working tree changes a frozen baseline input",
    )
    blob_listing = subprocess.check_output(
        ["git", "ls-tree", "-r", "HEAD"], cwd=ROOT, text=True
    )
    objects = {}
    for line in blob_listing.splitlines():
        entry, path = line.split("\t", 1)
        objects[path] = entry.split()[-1]
    for record in tracked:
        check(
            objects.get(record["path"]) == record["git_object"],
            f"Changed baseline input {record['path']}",
        )
    return {
        "base_revision": subprocess.check_output(
            ["git", "rev-parse", BASE], cwd=ROOT, text=True
        ).strip(),
        "baseline_files_in_audit": len(frozen),
        "baseline_git_objects_verified": len(tracked),
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Write a new manifest for a reviewed bundle",
    )
    args = parser.parse_args()
    result = snapshot()
    if args.freeze:
        OUT.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    else:
        archived = json.loads(OUT.read_bytes())
        if result != archived:
            curr, prev = result["sha256"], archived["sha256"]
            changed = [
                k
                for k in sorted(curr.keys() | prev.keys())
                if curr.get(k) != prev.get(k)
            ]
            raise ValueError(
                f"Freeze mismatch. Changed, added or missing files: {changed}"
            )
    print(
        f"Verified {len(result['sha256'])} presentation files and {result['baseline_git_objects_verified']} baseline Git objects."
    )
