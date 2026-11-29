"""Apply the validated device solver on a stage chosen by the joint reference ledger."""

import json
import sys
import time
from unittest.mock import patch

import g7_kinetic_gpu_extension_worker as bridge
import numpy as np
from g7_trt_gpu_v2_worker import run_with_synchronous_diagnostics

base = bridge.base
CPU = bridge.CPU


def solve(out, key):
    stage = key.split("-", 1)[0]
    if stage not in {"third", "next"}:
        raise ValueError("Unknown allocated upper mesh")
    assignment = CPU / f"{stage}_backend_assignment.json"
    plan = bridge.read(assignment)
    h = plan["selected_H"]
    (entry,) = [
        r
        for r in plan["assignments"]
        if r["backend"] == "gpu" and key == f"{stage}-{r['id']}-h{h}"
    ]
    ident = entry["id"]
    if (CPU / ident / f"H{h}").exists() or plan[
        "schema"
    ] != f"g7-trt-{stage}-backends-v1":
        raise ValueError("Conflict with a previous host solve or wrong assignment")
    prior = (
        CPU / ident / "H256"
        if stage == "third"
        else (bridge.ROOT / entry["source_folder"]).resolve()
    )
    if stage == "next":
        source_h = entry["source_H"]
        if (source_h, h) not in {(384, 512), (512, 640)}:
            raise ValueError("Unsupported source and refinement pair")
        if entry["source_backend"] == "cpu":
            want = CPU / ident / f"H{source_h}"
            if prior != want:
                raise ValueError("Unregistered parent CPU grid")
        elif entry["source_backend"] == "gpu":
            expected = CPU.parent / "kinetic_gpu" / f"third-{ident}-h{source_h}"
            if prior.parent != expected or not prior.name.startswith("attempt-"):
                raise ValueError("Unregistered parent GPU grid")
        else:
            raise ValueError("No qualifying prior backend")
    else:
        source_h = 256
    if bridge.read(prior / "result.json")["status"] != "passed":
        raise ValueError("Cannot extend a failed previous mesh")
    source = {
        name: base.k.base.sha(prior / keyname)
        for name, keyname in [
            ("source_fields_sha256", "fields.npz"),
            ("source_common_fields_sha256", "common_fields.npz"),
            ("source_result_sha256", "result.json"),
            ("source_timing_sha256", "timing.jsonl"),
        ]
    }
    if stage == "next" and any(entry[k] != v for k, v in source.items()):
        raise ValueError("Input grid fingerprints differ from the frozen allocation")
    worker = bridge.read(prior / "worker.json")
    if (
        worker["id"] != ident
        or worker["H"] != source_h
        or worker["status"] != "passed"
        or worker["kinetic_status"] != "passed"
        or worker["fields_sha256"] != source["source_fields_sha256"]
        or worker["common_fields_sha256"] != source["source_common_fields_sha256"]
    ):
        raise ValueError(
            "Previous scientific result does not match its sealed raw arrays"
        )
    j = bridge.read(CPU / ident / "H256/job.json")
    row = j["row"]
    if base.k.base.sha(bridge.ROOT / row["mask_path"]) != row["mask_sha256"]:
        raise ValueError("Native mask differs from the original allocation")
    with np.load(prior / "common_fields.npz", allow_pickle=False) as data:
        if not np.array_equal(
            data["solid"],
            np.pad(
                np.load(bridge.ROOT / row["mask_path"], allow_pickle=False),
                ((16, 16), (0, 0)),
            ),
        ):
            raise ValueError(
                "Registered native mask differs from the preceding solved grid"
            )
    j.update(
        H=h,
        assigned_backend="gpu",
        allocation_sha256=base.k.base.sha(assignment),
        source_H=source_h,
        source_backend=entry.get("source_backend", "cpu"),
        source_folder=prior.relative_to(bridge.ROOT).as_posix(),
        **source,
    )
    base.k.base.save(out / "job.json", j)
    started = time.perf_counter()

    def ledger(sc, solid):
        view, _, _ = base.host_snapshot(sc, True)
        sc.observed_pdf_view = view
        with (out / "timing.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    {
                        "step": sc.time_steps_run,
                        "elapsed_s": time.perf_counter() - started,
                    }
                )
                + "\n"
            )
        return base.CPU_LINK(view, solid)

    def face(sc, active, led):
        return base.CPU_FACE(sc.observed_pdf_view, active, led)

    with (
        patch.object(base.k.base, "setup", base.gpu_setup),
        patch.object(base.k, "link_measure", ledger),
        patch.object(base.k, "section_flux", face),
        patch.object(sys, "argv", ["kinetic", str(out / "job.json")]),
    ):
        base.native.main()
    scientific = bridge.read(out / "worker.json")
    passed = scientific["status"] == scientific["kinetic_status"] == "passed"
    base.k.base.save(
        out / "comparison.json",
        {
            "passed": passed,
            "backend": "gpu",
            "id": ident,
            "H": h,
            "reference_status": scientific["status"],
            "kinetic_status": scientific["kinetic_status"],
            "allocation_sha256": j["allocation_sha256"],
            "worker_sha256": base.k.base.sha(out / "worker.json"),
            **source,
        },
    )
    return passed


if __name__ == "__main__":
    raise SystemExit(run_with_synchronous_diagnostics(solve))
