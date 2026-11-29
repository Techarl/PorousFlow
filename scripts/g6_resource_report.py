"""Inventory the study's actual worker time, local outputs, downloads and hardware."""

import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = datetime.fromisoformat("2026-11-29T12:58:57+08:00")
OUT = ROOT / "reports/g6_resources.json"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def file_size(paths):
    files = set()
    for p in paths:
        if p.is_dir():
            files.update(f for f in p.rglob("*") if f.is_file())
        elif p.is_file() and p != OUT:
            files.add(p)
    return {"files": len(files), "bytes": sum(f.stat().st_size for f in files)}


def main():
    now = datetime.now(tz=START.tzinfo)
    receipt = read("reports/g6_reference_dataset.json")
    selection = read("reports/g6_models/selection.json")
    fit = [*selection["members"], *selection["screening_runs"]]
    jobs = [
        read(p) for p in sorted((ROOT / "artifacts/g6_models/gpu_jobs").glob("*.json"))
    ]
    if not jobs or any("wall_seconds" not in j for j in jobs):
        raise ValueError("GPU stages must all be terminal")
    runs = [
        json.loads(line)
        for line in (ROOT / "artifacts/g6/pool/runs.jsonl").read_text().splitlines()
    ]
    sizes = {
        "raw_geometries_masks_catalogs_and_logs": file_size([ROOT / "artifacts/g6"]),
        "numerical_reference_including_jit_cache": file_size(
            [ROOT / "artifacts/g6_reference"]
        ),
        "training_weights_exports_and_gpu_records": file_size(
            [ROOT / "artifacts/g6_models"]
        ),
        "demo_hdf_and_csv": file_size([ROOT / "artifacts/g6-demo-export"]),
        "git_release_archives_and_indices": file_size([ROOT / "data/releases/g6"]),
        "study_metadata_and_results": file_size(
            [*(ROOT / "reports").glob("g6*"), *(ROOT / "data/metadata").glob("g6*")]
        ),
    }
    disk = shutil.disk_usage(ROOT)
    download = {
        "fetch_response_body_bytes": sum(r["downloaded_bytes"] for r in runs),
        "independent_preflight_catalog_bytes": 691282,
        "pinned_provenance_source_bytes": sum(
            (ROOT / "artifacts/g6/pool" / n).stat().st_size
            for n in ("main.cpp", "helper.h")
        ),
    }
    out = {
        "status_at": now.isoformat(),
        "goal_start": START.isoformat(),
        "elapsed_seconds": (now - START).total_seconds(),
        "disk_usage_bytes": {"volume_total": disk.total, "volume_free": disk.free},
        "output_scopes": sizes,
        "logical_output_bytes": sum(r["bytes"] for r in sizes.values()),
        "disk_accounting": "Logical file lengths in named result paths and published copies. Excludes the existing environment, historical inputs, Git object store, shared tracking database, separate temporary QA checkouts and this receipt.",
        "acquisition_bytes": download,
        "total_recorded_new_download_bytes": sum(download.values()),
        "geometry_acquisition_runs": runs,
        "cpu_solver_process_wall_seconds": receipt[
            "inclusive_cpu_solver_process_seconds"
        ],
        "solver_total_seconds": sum(
            receipt["inclusive_cpu_solver_process_seconds"].values()
        ),
        "peak_production_solver_RSS_bytes": receipt["peak_rss_B"],
        "gpu_jobs": jobs,
        "gpu_job_wall_seconds": sum(j["wall_seconds"] for j in jobs),
        "timing_scope": "GPU stages include program setup and CPU baselines while holding the single-GPU lock. Solver process wall seconds sum both concurrent workers, including startup/compilation. Overlapping clocks must not be added for elapsed time.",
        "selected_and_screening_fit_seconds": sum(m["seconds"] for m in fit),
        "largest_peak_model_allocated_gpu_bytes": max(
            m.get("peak_allocated_bytes", 0) for m in fit
        ),
        "host": read("reports/g6_environment.json")["gpu"],
        "historical_smooth_CPU_worker_seconds": {
            "observed_pressure_modes": read("reports/g6_smooth_pod.json")["seconds"],
            "two_ridge_models_including_features": read(
                "reports/g6_smooth_scalar/result.json"
            )["worker_seconds"],
        },
    }
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(
        OUT.relative_to(ROOT),
        out["solver_total_seconds"],
        out["gpu_job_wall_seconds"],
        out["logical_output_bytes"],
    )


if __name__ == "__main__":
    main()
