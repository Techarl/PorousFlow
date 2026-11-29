"""A serial GPU job meter shared by both model stages on this workstation."""

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

BASE = Path(__file__).resolve().parents[1] / "artifacts/g6_models/gpu_jobs"


@contextmanager
def gpu_job(stage):
    BASE.mkdir(exist_ok=True, parents=True)
    with FileLock(str(BASE / "gpu.lock"), timeout=0):
        start = time.time()
        used = 0.0
        for path in BASE.glob("*.json"):
            record = json.loads(path.read_bytes())
            used += record.get(
                "wall_seconds", min(record["allowance"], start - record["start"])
            )
        # Leave five minutes of the eight-hour total available for short system checks;
        # additional allowance can be supplied to account for GPU work in other branches.
        allowance = min(
            8 * 3600
            - 300
            - used
            - float(os.getenv("POROUSFLOW_OTHER_GPU_SECONDS", "0")),
            float(os.getenv("POROUSFLOW_STUDY_DEADLINE", str(start + 12 * 3600)))
            - start,
        )
        if stage == "train":
            allowance -= 300  # allow the sealed evaluation forward passes to complete
        if allowance <= 0:
            raise TimeoutError("No remaining GPU/elapsed allowance")
        path = BASE / f"{stage}-{uuid4().hex[:10]}.json"
        record = {
            "stage": stage,
            "start": start,
            "started_utc": datetime.now(UTC).isoformat(),
            "allowance": allowance,
            "pid": os.getpid(),
            "status": "running",
        }

        def save(status):
            record["status"] = status
            if status != "running":
                record["wall_seconds"] = time.time() - start
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
            tmp.replace(path)

        def timeout():
            save("budget_limit")
            os._exit(124)

        save("running")
        timer = threading.Timer(allowance, timeout)
        timer.daemon = True
        timer.start()
        try:
            yield
        except BaseException:
            save("failed_or_interrupted")
            raise
        else:
            save("complete")
        finally:
            timer.cancel()
