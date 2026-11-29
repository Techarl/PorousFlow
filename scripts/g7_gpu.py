"""Use the project's metered single-GPU worker, carrying G6 consumption forward."""

import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import g6_models_budget as meter

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "artifacts/g7_models/gpu_jobs"


@contextmanager
def gpu_job(stage):
    prior = json.loads((ROOT / "reports/g6_resources.json").read_bytes())[
        "gpu_job_wall_seconds"
    ]
    deadline = datetime.fromisoformat("2026-12-01T12:58:57+08:00").timestamp()
    os.environ["POROUSFLOW_STUDY_DEADLINE"] = str(deadline)
    os.environ["POROUSFLOW_OTHER_GPU_SECONDS"] = str(prior)
    meter.BASE = JOBS
    with meter.gpu_job(stage):
        yield
