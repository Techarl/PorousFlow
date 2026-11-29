"""Verify/restore reference jobs and execute at most two bounded serial CPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import time
from uuid import uuid4

import g6_reference as ref
from s5b_run import sha, save

ROOT = ref.ROOT
BASE = ref.STAGE
PY = ROOT / "artifacts/s4_solver/env/Scripts/python.exe"
ENTRY = ROOT / "scripts/g6_reference.py"


def check_cached(dest, row, scale, drive):
    old = json.loads((dest / "result.json").read_bytes())
    if old["mask_sha256"] != row["mask_sha256"] or old["code_and_protocol_sha256_lf"] != ref.fingerprint() or old["scale"] != scale or old["drive_fraction"] != drive:
        raise ValueError(f"Cache identity mismatch for {dest}")
    for name, key in (("fields.npz","fields_sha256"),("history.jsonl","history_sha256")):
        if old.get(key) and sha(dest / name) != old[key]:
            raise ValueError(f"Cache checksum failed for {dest/name}")
    return old


def run(task):
    lane,job=task
    row, scale, drive, dest = job
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", row["id"]) or row["id"] in (".", ".."):
        raise ValueError("Unsafe sample id")
    if dest.exists():
        return check_cached(dest, row, scale, drive)
    dest.parent.mkdir(exist_ok=True, parents=True)
    work = BASE / "work" / f"{dest.name}-{uuid4().hex}"
    work.mkdir(exist_ok=False, parents=True)
    save(work/"job.json",dict(row=row,scale=scale,drive=drive))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    lane_dir = BASE / "jit" / str(lane)
    lane_dir.mkdir(parents=True, exist_ok=True)
    cfg = lane_dir/"config.json"
    if not cfg.exists():
        save(cfg, {"cache":{"object_cache":str(lane_dir/"objects")}})
    env.update(PYSTENCILS_CONFIG=str(cfg),PYSTENCILS_CACHE_DIR=str(lane_dir/"sympy-cache"))
    t = time.monotonic()
    with (work/"execution.log").open("w") as logger:
        try:
            proc = subprocess.run([str(PY),str(ENTRY),"--job",str(work/"job.json")],cwd=ROOT,env=env,
                                  stdout=logger,stderr=subprocess.STDOUT,timeout=ref.P["maximum_wall_seconds_per_solve"])
            if proc.returncode != 0:
                raise RuntimeError(f"Implementation/host error; see {work/'execution.log'}")
            result = json.loads((work/"worker.json").read_bytes())
        except subprocess.TimeoutExpired:
            result = dict(id=row["id"], status="timeout", scale=scale,drive_fraction=drive,
                          mask_sha256=row["mask_sha256"],code_and_protocol_sha256_lf=ref.fingerprint())
        finally:
            save(work/"resource.json",dict(process_wall_s=time.monotonic()-t))
    result["process_wall_s"] = json.loads((work/"resource.json").read_bytes())["process_wall_s"]
    save(work/"result.json",result)
    work.rename(dest)
    print(f"{row['id']} {scale}x U*{drive:g}: {result['status']} {result.get('step',0)} steps, {result['process_wall_s']:.2f}s",flush=True)
    return result


def spent():
    return sum(json.loads(p.read_bytes())["process_wall_s"] for p in BASE.rglob("resource.json"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("mode",choices=["feasibility","labels","probe"])
    args=parser.parse_args()
    rows=json.loads(args.manifest.read_bytes())["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate id in manifest")
    if args.mode=="labels":
        qa=json.loads((ROOT/"reports/g6_reference_qualification.json").read_bytes())
        if not qa["qualified"] or qa["code_and_protocol_sha256_lf"] != ref.fingerprint():
            raise ValueError("Qualified numerical reference required")
        if args.manifest.resolve() != (ROOT/"data/metadata/g6_split.json").resolve():
            raise ValueError("Use the frozen split for production")
        rows=sorted(rows,key=lambda r:0 if r["split"] in ("train","dev") else 1)
    jobs=[]
    for r in rows:
        if args.mode == "feasibility":
            cases=[(1,1.0,"nominal"),(1,.5,"half"),(2,1.0,"fine")]
        else:
            cases=[(1,1.0,"")]
        for sc,drive,case in cases:
            dest=BASE / ("controls" if args.mode=="feasibility" else args.mode) / r["id"]
            if case: dest=dest/case
            jobs.append((r,sc,drive,dest))
    # Dispatch pairs so a terminated/restarted controller cannot launch unsupervised jobs.
    import msvcrt
    BASE.mkdir(exist_ok=True,parents=True)
    lock= (BASE/"queue.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(0,len(jobs),2):
                pair=jobs[i:i+2]
                unfinished=sum(not task[3].exists() for task in pair)
                budget=(24 if args.mode=="labels" else 6)*3600
                if spent() + unfinished*ref.P["maximum_wall_seconds_per_solve"] > budget:
                    raise RuntimeError("Insufficient remaining CPU solver allowance to launch this pair")
                list(pool.map(run,enumerate(pair)))
    finally:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        lock.close()


if __name__=="__main__":
    main()
