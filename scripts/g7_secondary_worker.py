"""Validated FP64 kernel and original kinetic monitor, with frozen secondary geometry enrollment."""

import json
import sys
import time
from unittest.mock import patch

import g7_kinetic_gpu_extension_worker as bridge
import g7_secondary_accounting as a
from g7_trt_gpu_v2_worker import run_with_synchronous_diagnostics


def solve(out, stage):
    dispatch = a.read(out / "dispatch.json")
    mode = dispatch["secondary_accounting"]["mode"]
    entry = a.verify_stamp(out / "dispatch.json", dispatch, mode, require_meter=False)
    if stage != dispatch["stage"]:
        raise ValueError("Worker stage mismatch")
    (row,) = [r for r in a.read(a.SPLIT)["rows"] if r["id"] == entry["id"]]
    if (
        any(row[k] != entry[k] for k in ("id", "group_id", "split", "mask_sha256"))
        or a.sha(a.ROOT / row["mask_path"]) != entry["mask_sha256"]
    ):
        raise ValueError("Geometry differs from the frozen allocation")
    base = bridge.base
    job = {
        "row": row,
        "H": entry["H"],
        "assigned_backend": "gpu",
        "secondary_accounting": dispatch["secondary_accounting"],
        "protocol_sha256_lf": a.sha(base.native.SPEC, True),
        "worker_sha256_lf": a.sha(a.ROOT / "scripts/g7_native_trt_worker.py", True),
    }
    base.k.base.save(out / "job.json", job)
    start = time.perf_counter()

    def links(sc, solid):
        view, _, _ = base.host_snapshot(sc, True)
        sc.observed_pdf_view = view
        with (out / "timing.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    {
                        "step": sc.time_steps_run,
                        "elapsed_s": time.perf_counter() - start,
                    }
                )
                + "\n"
            )
        return base.CPU_LINK(view, solid)

    def flux(sc, active, led):
        return base.CPU_FACE(sc.observed_pdf_view, active, led)

    with (
        patch.object(base.k.base, "setup", base.gpu_setup),
        patch.object(base.k, "link_measure", links),
        patch.object(base.k, "section_flux", flux),
        patch.object(sys, "argv", ["kinetic", str(out / "job.json")]),
    ):
        base.native.main()
    r = a.read(out / "worker.json")
    ok = r["kinetic_status"] == r["status"] == "passed"
    base.k.base.save(
        out / "comparison.json",
        {
            "passed": ok,
            "physics": r["status"],
            "kinetic": r["kinetic_status"],
            "worker_sha256": a.sha(out / "worker.json"),
            "secondary_accounting": job["secondary_accounting"],
        },
    )
    return ok


if __name__ == "__main__":
    raise SystemExit(run_with_synchronous_diagnostics(solve))
