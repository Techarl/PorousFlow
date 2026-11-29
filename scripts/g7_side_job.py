"""Dispatch one human-reviewed G7+ worker through the primary Windows GPU meter."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, nullcontext
from datetime import datetime
from pathlib import Path

import g7_gpu
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
INBOX = ROOT.parent / "parallel_jobs/g7_plus"
ARCHIVE = ROOT / "artifacts/g7_plus/receipts"
PREFIX = "side-g7plus-"
SIDE_CAP = 7200
MIN_CLEANUP = 10


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get(path):
    return json.loads(Path(path).read_bytes().decode("utf-8-sig"))


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf8",
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def identity(request):
    request = Path(request).resolve()
    match = re.fullmatch(
        r"request_([A-Za-z0-9][A-Za-z0-9_-]{0,79})\.json", request.name
    )
    if not match or request.parent != INBOX.resolve():
        raise ValueError("Expected request_<job_id>.json in the main G7+ inbox")
    return match[1]


def tree_state(tree):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args])

    if tree != Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve():
        raise ValueError("Review the actual Git worktree root")
    head = git("rev-parse", "HEAD").decode().strip()
    tracked = git("diff", "--name-only", "-z", "HEAD", "--").split(b"\0")
    untracked = git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
    changes = {}
    for raw in sorted(set(tracked + untracked) - {b""}):
        name = os.fsdecode(raw)
        p = tree / name
        if p.is_symlink() or p.is_dir():
            raise ValueError(f"Review tree contains an ambiguous changed path: {p}")
        changes[name] = sha(p) if p.exists() else None
    version = hashlib.sha256(
        json.dumps([head, changes], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return {"head": head, "tree_sha256": version, "changed_files": changes}


def seconds(value, label):
    val = float(value)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Invalid {label}")
    return val


def admission(estimate, hard, reserve, records, prior, deadline_s):
    estimate, hard, reserve = [
        seconds(v, k)
        for v, k in [
            (estimate, "estimate"),
            (hard, "hard limit"),
            (reserve, "main reservation"),
        ]
    ]
    if estimate <= 0 or hard < estimate:
        raise ValueError(
            "Expected positive estimated seconds no larger than hard seconds"
        )
    if any(r.get("status") == "running" for r in records):
        raise Timeout("Another GPU meter is running or requires reconciliation")
    used = sum(seconds(r["wall_seconds"], "metered duration") for r in records)
    side = sum(r["wall_seconds"] for r in records if r["stage"].startswith(PREFIX))
    caps = {
        "side_remaining_s": SIDE_CAP - side,
        "global_after_main_reserve_s": 8 * 3600 - 300 - prior - used - reserve,
        "study_after_main_reserve_s": deadline_s - reserve,
    }
    if min(caps.values()) < hard + MIN_CLEANUP:
        raise Timeout(f"Insufficient allocation for hard limit plus cleanup: {caps}")
    return caps


def meter_budget(estimate, hard, reserve, own=None):
    records = [get(p) for p in g7_gpu.JOBS.glob("*.json") if p != own]
    goal = get(ROOT / "data/metadata/g7_goal_budget.json")
    prior = get(ROOT / "reports/g6_resources.json")["gpu_job_wall_seconds"]
    return admission(
        estimate,
        hard,
        reserve,
        records,
        prior,
        datetime.fromisoformat(goal["deadline_including_inter_goal_gap"]).timestamp()
        - time.time(),
    )


def inventory(paths):
    files = {}
    for p in paths:
        if p.is_symlink():
            raise ValueError(f"Linked product path {p}")
        candidates = [p] if p.is_file() else (p.rglob("*") if p.is_dir() else [])
        for f in candidates:
            if f.is_symlink() or getattr(f, "is_junction", lambda: False)():
                raise ValueError(f"Linked product {f}")
            if f.is_file():
                files[str(f.resolve())] = {"bytes": f.stat().st_size, "sha256": sha(f)}
    return files


def reviewed_paths(tree, values):
    if not isinstance(values, list) or not all(
        isinstance(p, str) and p for p in values
    ):
        raise ValueError("Reviewed paths must be a list of path strings")
    return [(tree / p).resolve() for p in values]


def transfer_count(path, key):
    node = get(path)
    for part in key.split("."):
        node = node[part]
    if isinstance(node, bool) or not isinstance(node, int) or node < 0:
        raise ValueError(
            "Actual transfer counter must contain nonnegative received bytes"
        )
    return node


def command(tree, plan):
    raw = plan["argv"]
    if not isinstance(raw, list) or not raw or not all(isinstance(s, str) for s in raw):
        raise ValueError("Expected reviewed argv tokens")
    python = raw[0].lower() in {"python", "python.exe"}
    exe = Path(sys.executable) if python else (tree / raw[0]).resolve()
    inputs = {
        (tree / name).resolve(): digest
        for name, digest in plan.get("inputs_sha256", {}).items()
    }
    for p, digest in inputs.items():
        if sha(p) != digest:
            raise ValueError(f"Reviewed input changed: {p}")
    executable_sha = sha(exe)
    if (
        not python
        and not exe.is_relative_to(tree)
        and plan.get("executable_sha256") != executable_sha
    ):
        raise ValueError("Supply executable_sha256 for an external executable")
    # HEAD and dirty-tree snapshots already bind tracked and nonignored worker files.
    # Also bind literal ignored/external scripts or configuration used by this command.
    for arg in ([str(exe)] if not python and exe.is_relative_to(tree) else []) + raw[
        1:
    ]:
        name = arg.split("=", 1)[1] if arg.startswith("--") and "=" in arg else arg
        if not name or len(name) > 260 or "\n" in name or name.startswith("-"):
            continue
        p = tree / name
        if (
            p.suffix.lower()
            not in {
                ".py",
                ".ps1",
                ".cmd",
                ".bat",
                ".json",
                ".yaml",
                ".yml",
                ".toml",
                ".exe",
            }
            or not p.is_file()
        ):
            continue
        p = p.resolve()
        if p in inputs:
            continue
        ignored = (
            not p.is_relative_to(tree)
            or subprocess.run(
                [
                    "git",
                    "-C",
                    str(tree),
                    "check-ignore",
                    "-q",
                    "--",
                    p.relative_to(tree).as_posix(),
                ],
                check=False,
            ).returncode
            == 0
        )
        if ignored:
            raise ValueError(
                f"Supply inputs_sha256 for ignored/external command input: {p}"
            )
    return [str(exe), *raw[1:]], executable_sha


def finish_artifacts(rec):
    before = rec.get("preexisting_files", {})
    paths = [Path(p) for p in rec["expected_outputs"]]
    downloads = [Path(p) for p in rec["download_files"]]
    after = inventory(paths)
    rec["products"] = after
    rec["downloads"] = inventory(downloads)
    retained = {**after, **rec["downloads"]}
    rec["product_bytes"] = sum(
        max(0, v["bytes"] - before.get(f, {}).get("bytes", 0))
        for f, v in retained.items()
    )
    if counter := rec.get("transfer_counter"):
        p = Path(counter["path"])
        try:
            if not p.is_file() or (
                counter["mode"] != "cumulative"
                and sha(p) == counter.get("before_sha256")
            ):
                raise ValueError("Missing fresh fetch receipt")
            count = transfer_count(p, counter["key"]) - counter["baseline"]
            if count < 0:
                raise ValueError("Network counter regressed")
            rec["download_bytes"] = count
            rec["download_accounting"] = "actual_fetch_counter"
            rec["download_evidence_sha256"] = sha(p)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rec["download_bytes"] = None
            rec["download_accounting"] = "needs_fetch_receipt"
            rec["download_accounting_note"] = str(exc)
            if rec["status"] == "complete":
                rec.update(
                    status="accounting_pending", error="Missing fresh transfer counter"
                )
    missing = [str(p) for p in paths + downloads if not p.exists()]
    if rec["status"] == "complete" and missing:
        rec.update(status="failed", error=f"Missing reviewed outputs: {missing}")
    log = Path(rec["log_path"])
    if log.is_file():
        rec["log_sha256"] = sha(log)
    return rec


def reconcile_meter(path, rec):
    if not path:
        return {"wall_seconds": 0}
    if path.parent != g7_gpu.JOBS.resolve() or not path.is_file():
        raise ValueError("Interrupted dispatch has a missing or foreign meter")
    info = get(path)
    if info["stage"] != PREFIX + rec["job_id"]:
        raise ValueError("Different job in interrupted ledger")
    if info["status"] == "running":
        # Job Objects kill descendants on dispatcher death. Exact final duration can be
        # unknowable after an external kill. Reserve a bounded charge, visibly separate
        # from measured GPU duration, while holding the same upstream device lock.
        with FileLock(str(g7_gpu.JOBS / "gpu.lock"), timeout=0):
            info = get(path)
            if info["status"] == "running":
                upper = min(
                    max(0, time.time() - info["start"]),
                    rec["hard_s"] + MIN_CLEANUP,
                    info["allowance"],
                )
                info.update(
                    status="interrupted_charge_bound",
                    wall_seconds=upper,
                    wall_seconds_is_upper_bound=True,
                )
                save(path, info)
    return info


def windows_worker(argv, tree, env, log, hard, started):
    import msvcrt

    import win32api
    import win32con
    import win32event
    import win32job
    import win32process

    # Assign the child while suspended, before it can fork. Closing our sole job handle also
    # kills all descendants if the owning dispatcher is terminated externally.
    job = win32job.CreateJobObject(None, "Local\\PorousFlowSide" + uuid.uuid4().hex)
    with ExitStack() as stack:
        stack.callback(job.Close)
        lim = win32job.QueryInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation
        )
        lim["BasicLimitInformation"]["LimitFlags"] |= (
            win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        win32job.SetInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation, lim
        )
        inp = stack.enter_context(open(os.devnull, "rb"))
        out = stack.enter_context(log.open("ab", buffering=0))
        si = win32process.STARTUPINFO()
        si.dwFlags = win32con.STARTF_USESTDHANDLES | win32con.STARTF_USESHOWWINDOW
        si.wShowWindow = win32con.SW_HIDE

        def handle(file):
            proc = win32api.GetCurrentProcess()
            h = win32api.DuplicateHandle(
                proc,
                msvcrt.get_osfhandle(file.fileno()),
                proc,
                0,
                True,
                win32con.DUPLICATE_SAME_ACCESS,
            )
            stack.callback(h.Close)
            return h

        si.hStdInput = handle(inp)
        si.hStdOutput = handle(out)
        si.hStdError = si.hStdOutput
        proc, thread, pid, _ = win32process.CreateProcess(
            argv[0],
            subprocess.list2cmdline(argv),
            None,
            None,
            True,
            0x08000000 | win32con.CREATE_SUSPENDED,
            env,
            str(tree),
            si,
        )
        stack.callback(proc.Close)
        stack.callback(thread.Close)
        try:
            win32job.AssignProcessToJobObject(job, proc)
            started(pid)
            win32process.ResumeThread(thread)
            timed = (
                win32event.WaitForSingleObject(proc, max(1, int(hard * 1000)))
                == win32event.WAIT_TIMEOUT
            )
            if timed:
                win32job.TerminateJobObject(job, 124)
            win32event.WaitForSingleObject(proc, 5000)
            code = win32process.GetExitCodeProcess(proc)
        except BaseException:
            win32api.TerminateProcess(proc, 125)
            raise
        finally:
            win32job.TerminateJobObject(job, 125)
            end = time.monotonic() + 3
            while win32job.QueryInformationJobObject(
                job, win32job.JobObjectBasicAccountingInformation
            )["ActiveProcesses"]:
                if time.monotonic() >= end:
                    raise RuntimeError("Could not confirm descendant tree termination")
                time.sleep(0.02)
        return int(code), timed


def dispatch(request, review, review_sha, reserve):
    reserve = seconds(reserve, "main reservation")
    key = identity(request)
    raw_request = Path(request).read_bytes()
    json.loads(
        raw_request.decode("utf-8-sig")
    )  # The raw inbox accepts arbitrary JSON schemas.
    raw_review = Path(review).read_bytes()
    checked = hashlib.sha256(raw_review).hexdigest()
    if checked.lower() != review_sha.lower():
        raise ValueError("Reviewed plan SHA differs")
    plan = json.loads(raw_review.decode("utf-8-sig"))
    if not isinstance(plan, dict):
        raise TypeError("The normalized review must be a JSON object")
    reqsha = hashlib.sha256(raw_request).hexdigest()
    if plan["request_sha256"] != reqsha:
        raise ValueError("Incoming request changed after human review")
    local = ARCHIVE / f"receipt_{key}.json"
    mirror = INBOX / f"receipt_{key}.json"
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ARCHIVE / f"{key}.lock"), timeout=0):

        def publish(r):
            save(local, r)
            save(mirror, r)
            return r

        previous = get(local) if local.exists() else None
        if previous is None and mirror.exists():
            raise ValueError(
                "An unowned inbox receipt already exists. Reconcile its origin before dispatch"
            )
        if previous:
            revise = not previous["dispatched"] and previous["status"] in (
                "deferred",
                "rejected",
            )
            if previous["request_sha256"] != reqsha or (
                previous["review_sha256"] != checked and not revise
            ):
                raise ValueError(
                    "Job ID already bound to a different request or review"
                )
            if previous["status"] in ("allocating", "running", "worker_exited"):
                mpath = previous.get("meter_path")
                if not mpath and previous["kind"] == "gpu":
                    candidates = [
                        p
                        for p in g7_gpu.JOBS.glob(PREFIX + key + "-*.json")
                        if (entry := get(p))["stage"] == PREFIX + key
                        and entry["start"] >= previous["allocation_started_unix"]
                    ]
                    if len(candidates) > 1:
                        raise ValueError(
                            "Multiple GPU ledger entries for this allocation"
                        )
                    if candidates:
                        previous["meter_path"] = mpath = (
                            candidates[0].relative_to(ROOT).as_posix()
                        )
                info = reconcile_meter(
                    (ROOT / mpath).resolve() if mpath else None, previous
                )
                previous.update(
                    status=previous.get(
                        "worker_status",
                        "interrupted" if previous["dispatched"] else "deferred",
                    ),
                    gpu_wall_seconds=None
                    if info.get("wall_seconds_is_upper_bound")
                    else info.get("wall_seconds"),
                    gpu_charge_upper_seconds=info["wall_seconds"]
                    if info.get("wall_seconds_is_upper_bound")
                    else None,
                    recovery_note="Recovered after dispatcher exited; no worker restarted",
                )
                return publish(
                    finish_artifacts(previous) if previous["dispatched"] else previous
                )
            if previous["status"] not in {"deferred", "rejected"}:
                if previous.get("download_accounting") == "needs_fetch_receipt":
                    previous.update(
                        status=previous.get("worker_status", previous["status"])
                    )
                    return publish(finish_artifacts(previous))
                if previous["status"] == "complete" and any(
                    not Path(name).is_file() or sha(name) != info["sha256"]
                    for name, info in {
                        **previous.get("products", {}),
                        **previous.get("downloads", {}),
                    }.items()
                ):
                    raise ValueError(
                        "Completed job outputs have changed. Original receipt retained; worker not repeated"
                    )
                save(mirror, previous)
                return previous
        rec = {
            "schema": "g7-side-receipt-v1",
            "job_id": key,
            "request_sha256": reqsha,
            "review_sha256": checked,
            "request_path": str(request.resolve()),
            "review_path": str(review.resolve()),
            "kind": plan.get("kind"),
            "status": "rejected",
            "dispatched": False,
            "product_bytes": 0,
            "download_bytes": 0,
            "download_accounting": "no_network",
            "meter_path": None,
            "gpu_wall_seconds": 0,
            "exit_code": None,
        }
        before = {}
        outputs = []
        downloads = []
        meter = None
        try:
            kind = plan["kind"]
            if kind == "cpu_solver":
                rec.update(
                    status="deferred", error="Requires the main CPU solver queue"
                )
                return publish(rec)
            if (
                kind not in ("gpu", "cpu_qa")
                or plan.get("unmetered_worker") is not True
            ):
                raise ValueError(
                    "Review a GPU worker without its own meter, or non-solver CPU QA"
                )
            tree = Path(plan["worktree"]).resolve()
            if tree == ROOT:
                raise ValueError("Use the reviewed side worktree")
            state = tree_state(tree)
            if any(plan[k] != state[k] for k in ("head", "tree_sha256")):
                raise ValueError("Worktree version or contents changed after review")
            argv, executable_sha = command(tree, plan)
            hard = seconds(plan["hard_seconds"], "hard limit")
            estimate = seconds(plan["estimated_seconds"], "estimate")
            if not 0 < estimate <= hard:
                raise ValueError("Expected positive estimate no larger than hard limit")
            outputs = reviewed_paths(tree, plan.get("outputs", []))
            downloads = reviewed_paths(tree, plan.get("downloads", []))
            allowed = [
                tree,
                INBOX.resolve(),
                *reviewed_paths(tree, plan.get("extra_product_roots", [])),
            ]
            if any(p == Path(p.anchor) or p == ROOT for p in allowed):
                raise ValueError("A drive or primary checkout cannot be a product root")
            if any(
                not any(p != base and p.is_relative_to(base) for base in allowed)
                or (p.is_relative_to(ROOT) and not p.is_relative_to(tree))
                or p in (tree, INBOX, request.resolve(), mirror.resolve())
                for p in outputs + downloads
            ):
                raise ValueError("Output exceeds reviewed worktree/inbox/product roots")
            before = inventory(outputs + downloads)
            rec.update(
                expected_outputs=list(map(str, outputs)),
                download_files=list(map(str, downloads)),
                preexisting_files=before,
            )
            counter = plan.get("transfer_counter")
            if plan.get("network", "none") != "none" or downloads or counter:
                if not isinstance(counter, dict):
                    raise ValueError(
                        "Networking requires an actual fetch-byte counter including failed attempts"
                    )
                p = (tree / counter["path"]).resolve()
                mode = counter.get("mode", "per_job")
                if mode not in ("per_job", "cumulative"):
                    raise ValueError("Unknown network counter mode")
                base = (
                    transfer_count(p, counter["key"])
                    if mode == "cumulative" and p.exists()
                    else 0
                )
                rec["transfer_counter"] = {
                    "path": str(p),
                    "key": counter["key"],
                    "mode": mode,
                    "baseline": base,
                    "before_sha256": sha(p) if p.is_file() else None,
                }
            rec.update(
                argv=argv,
                executable_sha256=executable_sha,
                worktree=str(tree),
                head=state["head"],
                tree_sha256=state["tree_sha256"],
                estimate_s=estimate,
                hard_s=hard,
                main_reserved_s=reserve,
            )
            if kind == "gpu":
                rec["budget"] = meter_budget(estimate, hard, reserve)
            log = INBOX / f"log_{key}.txt"
            if log.exists() and not previous:
                raise ValueError("An existing unowned worker log requires review")
            rec["log_path"] = str(log)
            stage = PREFIX + key
            with ExitStack() as ownership:
                # Standard G6/G7 side worktree meters cannot open their own worker locks.
                for scope in ("g6_models", "g7_models"):
                    hold = tree / "artifacts" / scope / "gpu_jobs/gpu.lock"
                    hold.parent.mkdir(parents=True, exist_ok=True)
                    ownership.enter_context(FileLock(str(hold), timeout=0))
                rec.update(status="allocating", allocation_started_unix=time.time())
                publish(rec)
                with g7_gpu.gpu_job(stage) if kind == "gpu" else nullcontext():
                    if kind == "gpu":
                        meter = next(
                            p
                            for p in g7_gpu.JOBS.glob(stage + "-*.json")
                            if (v := get(p))["stage"] == stage
                            and v["pid"] == os.getpid()
                            and v["status"] == "running"
                        )
                        rec["meter_path"] = meter.relative_to(ROOT).as_posix()
                        rec["budget"] = meter_budget(estimate, hard, reserve, meter)
                    rec.update(status="running", started_unix=time.time())
                    if counter:
                        rec.update(
                            download_accounting="awaiting_fetch_counter",
                            download_bytes=None,
                        )
                    publish(rec)

                    def started(pid):
                        rec.update(pid=pid, dispatched=True)
                        publish(rec)

                    env = {**os.environ, "POROUSFLOW_PARENT_DISPATCH": key}
                    if kind == "cpu_qa":
                        env["CUDA_VISIBLE_DEVICES"] = "-1"
                    remaining = (
                        hard - (time.time() - get(meter)["start"]) if meter else hard
                    )
                    if remaining <= 0:
                        raise TimeoutError("Approved hard limit consumed by setup")
                    code, timed = windows_worker(
                        argv, tree, env, log, remaining, started
                    )
                    status = (
                        "timeout" if timed else ("complete" if code == 0 else "failed")
                    )
                    rec.update(
                        exit_code=code,
                        status="worker_exited",
                        worker_status=status,
                        worker_finished_unix=time.time(),
                    )
                    publish(rec)
                    rec["status"] = status
                    if rec["status"] != "complete":
                        raise RuntimeError(
                            f"Worker ended with {rec['status']} (exit {code})"
                        )
        except (Timeout, TimeoutError) as e:
            rec.update(
                status="deferred" if not rec["dispatched"] else "failed", error=str(e)
            )
        except Exception as e:  # noqa: BLE001 -- preserve a receipt at the process boundary
            if rec["status"] not in ("failed", "timeout"):
                rec["status"] = "failed" if rec["dispatched"] else "rejected"
            rec["error"] = str(e)
        finally:
            if meter and meter.is_file():
                rec["gpu_wall_seconds"] = get(meter).get("wall_seconds")
        if rec["dispatched"]:
            rec["finished_unix"] = time.time()
            rec["wall_seconds"] = rec["finished_unix"] - rec["started_unix"]
            finish_artifacts(rec)
        return publish(rec)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("request", type=Path)
    inspect.add_argument("--worktree", type=Path)
    run = commands.add_parser("run")
    run.add_argument("request", type=Path)
    run.add_argument("--review", required=True, type=Path)
    run.add_argument("--review-sha256", required=True)
    run.add_argument("--reserve-main-s", type=float, required=True)
    args = cli.parse_args()
    if args.action == "inspect":
        result = {
            "job_id": identity(args.request),
            "request_sha256": sha(args.request),
            "request": get(args.request),
        }
        if args.worktree:
            result.update(tree_state(args.worktree.resolve()))
    else:
        if ROOT != Path("C:/PorousFLow/repo").resolve():
            raise ValueError(
                "Dispatch only from the primary checkout C:/PorousFLow/repo"
            )
        result = dispatch(
            args.request, args.review, args.review_sha256, args.reserve_main_s
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status", "complete") == "complete" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ValueError,
        OSError,
        Timeout,
        subprocess.CalledProcessError,
        KeyError,
        TypeError,
    ) as exc:
        print(json.dumps({"status": "conflict", "error": str(exc)}, ensure_ascii=False))
        raise SystemExit(1) from None
