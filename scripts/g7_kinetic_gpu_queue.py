"""Run one prespecified primary kinetic-device check under the existing GPU meter."""

import argparse
import os
import sys
import time
from pathlib import Path

import g7_gpu
from filelock import FileLock
from g7_final_memory import remaining
from g7_side_job import get, save, sha, windows_worker

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "data/metadata/g7_gpu_kinetic_protocol.json"
WORKER = ROOT / "scripts/g7_kinetic_gpu_worker.py"
COMPILER = ROOT / "scripts/g7_kinetic_nvcc.py"
OUT = ROOT / "artifacts/g7_reference/kinetic_gpu"
PY = ROOT / "artifacts/s4_solver/env/Scripts/python.exe"


def finish(out, receipt, info):
    seconds = info.get("wall_seconds")
    if seconds is None:
        raise ValueError("GPU meter has no terminal time")
    receipt["process_wall_s"] = seconds
    receipt["wall_seconds_is_upper_bound"] = info.get(
        "wall_seconds_is_upper_bound", False
    )
    receipt["files"] = {
        p.name: sha(p)
        for p in out.iterdir()
        if p.is_file() and p.name not in {"dispatch.json", "result.json"}
    }
    if (out / "comparison.json").is_file():
        c = get(out / "comparison.json")
        receipt["numerically_passed"] = c["passed"]
        if (
            c.get("cpu_process_wall_s")
            and not receipt["wall_seconds_is_upper_bound"]
            and receipt["status"] == "passed"
        ):
            receipt["cpu_over_gpu_inclusive_wall_ratio"] = (
                c["cpu_process_wall_s"] / seconds
            )
    save(out / "result.json", receipt)
    return receipt


def inspect_terminal(out):
    r = get(out / "result.json")
    for n, d in r["files"].items():
        if sha(out / n) != d:
            raise ValueError(f"Previous GPU evidence changed: {out / n}")
    return r


def recover(out, rec):
    meter = (ROOT / rec["meter_path"]) if rec.get("meter_path") else None
    if not meter:
        candidates = [
            p
            for p in g7_gpu.JOBS.glob(rec["meter_stage"] + "-*.json")
            if (j := get(p))["stage"] == rec["meter_stage"]
            and j["pid"] == rec["launcher_pid"]
            and j["start"] >= rec["allocation_start"]
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Interrupted allocation has no unique main meter; inspect before retry"
            )
        meter = candidates[0]
        rec["meter_path"] = meter.relative_to(ROOT).as_posix()
    if meter.parent != g7_gpu.JOBS or not meter.is_file():
        raise ValueError("Missing original GPU meter")
    info = get(meter)
    if info["status"] == "running":
        with FileLock(str(g7_gpu.JOBS / "gpu.lock"), timeout=0):
            upper = min(
                max(0, time.time() - info["start"]),
                rec["hard_seconds"] + 10,
                info["allowance"],
            )
            info.update(
                status="interrupted_charge_bound",
                wall_seconds=upper,
                wall_seconds_is_upper_bound=True,
            )
            save(meter, info)
    if rec["status"] in {"allocating", "running"}:
        rec.update(
            status="interrupted", error="Owner stopped before recording worker exit"
        )
    return finish(out, rec, info)


def dispatch(stage, retry, reserve):
    config = get(SPEC)["stages"][stage]
    cap = config["hard_seconds"]
    fingerprints = {p.name: sha(p) for p in [SPEC, WORKER, COMPILER, Path(__file__)]}
    base = OUT / stage
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "dispatcher.lock"), timeout=0):
        prev = sorted(base.glob("attempt-*"))
        if prev:
            last = prev[-1]
            rec = (
                inspect_terminal(last)
                if (last / "result.json").exists()
                else recover(last, get(last / "dispatch.json"))
            )
            if rec["status"] == "passed" or not retry:
                print(last, rec["status"], rec["process_wall_s"], flush=True)
                return rec["status"] == "passed"
            if rec["sources"] == fingerprints:
                raise ValueError(
                    "Review the failed attempt before retrying; no registered implementation correction"
                )
        if stage == "native":
            prior = sorted((OUT / "tiny").glob("attempt-*/result.json"))
            if not prior:
                raise ValueError("Small-domain bridge required")
            tiny = inspect_terminal(prior[-1].parent)
            if tiny["status"] != "passed" or tiny["sources"] != fingerprints:
                raise ValueError(
                    "Small-domain parity required with the same worker and protocol"
                )
        if not reserve >= 0 or min(remaining()) < cap + 10 + reserve:
            raise ValueError("Insufficient solver/feasibility budget after reservation")
        out = base / f"attempt-{len(prev) + 1:03d}"
        stage_id = "reference-kinetic-gpu-" + stage
        start = time.time()
        receipt = {
            "status": "allocating",
            "stage": stage,
            "attempt": len(prev) + 1,
            "sources": fingerprints,
            "meter_stage": stage_id,
            "hard_seconds": cap,
            "main_numerical_reserve_s": reserve,
            "launcher_pid": os.getpid(),
            "allocation_start": start,
            "exit_code": None,
        }
        # Lock acquisition failures have no worker, no GPU charge and no attempt.
        with g7_gpu.gpu_job(stage_id):
            (mpath,) = [
                p
                for p in g7_gpu.JOBS.glob(stage_id + "-*.json")
                if (j := get(p))["pid"] == os.getpid()
                and j["stage"] == stage_id
                and j["status"] == "running"
            ]
            info = get(mpath)
            out.mkdir()
            receipt["meter_path"] = mpath.relative_to(ROOT).as_posix()
            save(out / "dispatch.json", receipt)
            try:
                if info["allowance"] < cap + 10:
                    raise ValueError("Insufficient GPU allowance")
                config_path = out / "jit.json"
                save(config_path, {"cache": {"object_cache": str(out / "objects")}})
                env = {
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "PYSTENCILS_CONFIG": str(config_path),
                    "PYSTENCILS_CACHE_DIR": str(out / "sympy-cache"),
                    "CUPY_CACHE_DIR": str(out / "cupy-cache"),
                    "POROUSFLOW_KINETIC_GPU_METER": str(mpath),
                }
                toolkit = (
                    Path(os.environ.get("ProgramFiles", "C:/Program Files"))
                    / "NVIDIA GPU Computing Toolkit/CUDA/v12.5"
                )
                if (toolkit / "bin/nvrtc64_120_0.dll").is_file():
                    env.update(
                        CUDA_PATH=str(toolkit),
                        PATH=str(toolkit / "bin") + os.pathsep + env.get("PATH", ""),
                    )
                argv = [str(PY), str(WORKER), stage, str(out)]
                receipt["argv"] = argv

                def started(pid):
                    receipt.update(pid=pid, status="running")
                    save(out / "dispatch.json", receipt)

                code, timed = windows_worker(
                    argv,
                    ROOT,
                    env,
                    out / "execution.log",
                    max(0.001, cap - (time.time() - info["start"])),
                    started,
                )
                receipt.update(
                    exit_code=code,
                    status="timeout"
                    if timed
                    else (
                        "passed"
                        if code == 0
                        and (out / "comparison.json").is_file()
                        and get(out / "comparison.json").get("passed")
                        else "failed"
                    ),
                )
            except BaseException as exc:  # noqa: BLE001 -- preserve interrupted process accounting
                receipt.update(
                    status="interrupted"
                    if isinstance(exc, KeyboardInterrupt)
                    else "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                save(out / "dispatch.json", receipt)
        final = finish(out, receipt, get(mpath))
        print(out, final["status"], final["process_wall_s"], flush=True)
        return final["status"] == "passed"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("tiny", "native"))
    cli.add_argument(
        "--reserve-reference-s",
        required=True,
        type=float,
        help="Reservation for other main numerical workers",
    )
    cli.add_argument("--retry-after-fix", action="store_true")
    args = cli.parse_args()
    sys.exit(
        0 if dispatch(args.stage, args.retry_after_fix, args.reserve_reference_s) else 1
    )
