"""Cumulative research costs measured against the active G7 goal and prior G6 receipts."""

import json
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from g7_secondary_accounting import verified_production

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
REPORT = ROOT / "reports/g7_resources.json"


def read(p):
    return json.loads(p.read_bytes())


def solver_charges(root):
    """Yield each terminal job once, with the same classification used at admission."""
    for path in root.rglob("result.json"):
        job = read(path)
        if "process_wall_s" not in job:
            continue
        scope = path.relative_to(root).parts[0]
        production = scope in ("labels", "expansion_labels", "refine4") or (
            scope == "trt_secondary_labels" and verified_production(path, job)
        )
        yield scope, job, not production


def disk_bytes(paths):
    seen = set()
    for p in paths:
        if p.is_dir():
            seen.update(f for f in p.rglob("*") if f.is_file())
        elif p.is_file():
            seen.add(p)
    seen.discard(REPORT)
    total = 0
    for file in seen:
        try:
            total += file.stat().st_size
        except FileNotFoundError:
            # Atomic publication may remove a temporary file during a live snapshot.
            continue
    return total


def main():
    spec = read(ROOT / "data/metadata/g7_goal_budget.json")
    prior = spec["prior"]
    now = datetime.now().astimezone()
    deadline = datetime.fromisoformat(spec["deadline_including_inter_goal_gap"])
    solver = defaultdict(float)
    job_counts = defaultdict(int)
    ref = ART / "g7_reference"
    qualification_seconds = 0
    validated_secondary_label_seconds = 0
    for scope, job, qualification in solver_charges(ref):
        seconds = job["process_wall_s"]
        solver[scope] += seconds
        job_counts[f"{scope}/{job['status']}"] += 1
        if qualification:
            qualification_seconds += seconds
        elif scope == "trt_secondary_labels":
            validated_secondary_label_seconds += seconds
    g7_jobs = [read(p) for p in sorted((ART / "g7_models/gpu_jobs").glob("*.json"))]
    gpu_spent = sum(
        j.get("wall_seconds", max(0, now.timestamp() - j["start"])) for j in g7_jobs
    )
    branch = read(ROOT / "data/metadata/g7_plus_budget.json")
    side_gpu = sum(
        j.get("wall_seconds", max(0, now.timestamp() - j["start"]))
        for j in g7_jobs
        if j["stage"].startswith(branch["gpu_stage_prefix"])
    )
    # Only primary-scheduler receipts carry measured output and download costs.
    # GPU time is already in g7_jobs and must never be charged again here.
    branch_receipts = {
        p.stem.removeprefix("receipt_"): read(p)
        for p in sorted((ART / "g7_plus/receipts").glob("receipt_*.json"))
    }
    branch_products = sum(v["product_bytes"] for v in branch_receipts.values())
    unmeasured_downloads = sorted(
        k for k, v in branch_receipts.items() if v["download_bytes"] is None
    )
    branch_downloads = sum(v["download_bytes"] or 0 for v in branch_receipts.values())
    sizes = {
        "science_artifacts": disk_bytes(ART.glob("g7*")),
        "independent_modeling_job_outputs": branch_products,
        "published_archives": disk_bytes([ROOT / "data/releases/g7"]),
        "metadata_and_results": disk_bytes(
            [*(ROOT / "reports").glob("g7*"), *(ROOT / "data/metadata").glob("g7*")]
        ),
    }
    # Charge checkout copies conservatively, even when the extra worktree was
    # prepared before registration. Its shared Git object store is counted once.
    roots = {
        Path(v["worktree"]).resolve()
        for v in branch_receipts.values()
        if v.get("dispatched") and v.get("worktree")
    }
    side_roots = [
        p
        for p in roots
        if p.is_dir()
        and not p.is_relative_to(ROOT)
        and not any(base in p.parents for base in roots)
    ]
    copied_outputs = {
        Path(f).resolve()
        for v in branch_receipts.values()
        for f in v.get("products", {})
        if any(Path(f).resolve().is_relative_to(p) for p in side_roots)
    }
    sizes["independent_modeling_checkout_excluding_metered_outputs"] = max(
        0, disk_bytes(side_roots) - disk_bytes(copied_outputs)
    )
    qa_meta = ROOT / "reports/g7_qa_storage.json"
    qa = read(qa_meta)["directories"] if qa_meta.is_file() else []
    qa_sizes = {}
    for record in qa:
        base = Path(record["path"])
        # The clean checkout includes its release archives and artifact restores.
        # Preserve the documented expenditure on other machines without these temporary QA folders.
        count = disk_bytes([base]) if base.is_dir() else 0
        qa_sizes[base.name] = max(record["measured_bytes"], count)
    # Count the prior clean checkout separately to conservatively charge restored duplicates.
    prev_disk = sum(
        prior[k]
        for k in (
            "product_scopes_bytes",
            "extra_clean_worktree_bytes",
            "extra_upstream_worktree_bytes",
        )
    )
    downloads = sum(
        r.get("downloaded_bytes", 0)
        for p in (ART / "g7").rglob("*.jsonl")
        for line in p.read_text(encoding="utf-8-sig").splitlines()
        if line
        for r in [json.loads(line)]
    )
    all_cpu = prior["cpu_solver_process_s"] + sum(solver.values())
    feas = prior["reference_feasibility_s"] + qualification_seconds
    all_gpu = prior["gpu_job_s"] + gpu_spent
    work_and_qa = prev_disk + sum(sizes.values()) + sum(qa_sizes.values())
    git_dir = subprocess.check_output(
        ["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True
    ).strip()
    # Include the complete primary object database as a conservative upper bound.
    # Separating it avoids assigning pre-G6 Git objects to newly produced research data.
    object_bytes = disk_bytes([ROOT / git_dir / "objects"])
    downloaded = prior["download_bytes"] + downloads + branch_downloads
    record = dict(
        as_of=now.isoformat(),
        deadline=deadline.isoformat(),
        prior=prior,
        solver_process_seconds_g7=dict(solver),
        numerical_job_counts=dict(job_counts),
        gpu_jobs_g7=g7_jobs,
        local_output_bytes_g7=sizes,
        total_solver_process_s=all_cpu,
        total_feasibility_s=feas,
        reference_cost_breakdown=dict(
            registered_qualification_seconds=feas,
            independently_verified_secondary_production_seconds=validated_secondary_label_seconds,
            uniform_x4_production_seconds=solver.get("refine4", 0.0),
            qualification_plus_uniform_x4_seconds=feas + solver.get("refine4", 0.0),
            protocol="data/metadata/g7_refinement_protocol.json",
            definition="The full-cohort second-resolution label set counts once in total solver time; targeted controls and adaptive checks count in qualification. GPU kinetic validation also consumes its actual time on the shared GPU meter.",
        ),
        total_gpu_stage_s=all_gpu,
        independent_modeling=dict(
            gpu_job_seconds_in_main_total=side_gpu,
            gpu_limit_seconds=branch["max_exploratory_gpu_job_seconds"],
            remaining_branch_seconds=max(
                0,
                min(
                    branch["max_exploratory_gpu_job_seconds"] - side_gpu,
                    8 * 3600 - all_gpu,
                ),
            ),
            final_receipts=sorted(
                k
                for k, v in branch_receipts.items()
                if v.get("dispatched")
                and v["status"] in ("complete", "failed", "timeout", "interrupted")
            ),
            receipt_status={k: v["status"] for k, v in branch_receipts.items()},
            external_output_bytes=branch_products,
            verified_external_download_bytes=branch_downloads,
            missing_download_counters=unmeasured_downloads,
            main_meter="artifacts/g7_models/gpu_jobs",
            inbox=branch["inbox"],
        ),
        total_download_bytes=downloaded if not unmeasured_downloads else None,
        measured_download_bytes_lower_bound=downloaded,
        g7_independent_QA_bytes=qa_sizes,
        cumulative_product_bytes_including_previous_QA=work_and_qa,
        primary_git_object_database_bytes_including_pre_G6=object_bytes,
        products_and_QA_plus_all_primary_git_objects_B=work_and_qa + object_bytes,
        remaining_bytes=dict(
            downloaded=2 * 1024**3 - downloaded if not unmeasured_downloads else None,
            products_with_full_primary_git_charge=15 * 1024**3
            - work_and_qa
            - object_bytes,
        ),
        wall_s_since_G6=(
            now - datetime.fromisoformat(spec["previous_goal_start"])
        ).total_seconds(),
        g7_wall_s=now.timestamp() - spec["client_goal_created_unix"],
        volume_free_B=shutil.disk_usage(ROOT).free,
        remaining_hours=dict(
            elapsed=(deadline - now).total_seconds() / 3600,
            gpu=8 - all_gpu / 3600,
            cpu_solver=24 - all_cpu / 3600,
            reference_feasibility=6 - feas / 3600,
        ),
        definitions="Completed solver worker wall time incl setup, summed for up to two simultaneous jobs. GPU worker wall includes setup/failures and active elapsed at snapshot. Working science tree excludes its Git object store and preexisting environment. Independent QA directories are charged separately by their full logical contents. Numerical support jobs outside the queue, when present, require their own metered receipt.",
    )
    tmp = REPORT.with_name(f".g7_resources-{uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        tmp.replace(REPORT)
    finally:
        tmp.unlink(missing_ok=True)
    print(record["remaining_hours"], record["total_download_bytes"], sizes)


if __name__ == "__main__":
    main()
