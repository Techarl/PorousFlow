"""Freeze disjoint backend assignments using only measured numerical budgets and times."""

import argparse
import itertools

from g7_native_trt_queue import BASE, job_folder, remaining
from g7_native_trt_third import forecast
from g7_reference_queue import ROOT, mac, read, save


def list_order(offers, rows):
    order = sorted(offers, key=lambda k: (offers[k]["reserve_s"], k))
    if not order:
        return []
    top = order[0]

    def narrow(k):
        return rows[k]["metrics"]["128"]["clearance_px"] <= 2

    different = [k for k in order[1:] if narrow(k) != narrow(top)]
    if different:
        return [top, different[0]] + [k for k in order if k not in (top, different[0])]
    return order


def makespan(cpu, gpu):
    if gpu:
        return max(sum(cpu), sum(gpu))
    loads = [0, 0]
    for t in cpu:
        i = loads.index(min(loads))
        loads[i] += t
    return max(loads)


def choose(h, offers, rows, gpu_offers, total_s, gpu_s, override_s, review):
    order = list_order(offers, rows)
    best = None
    for states in itertools.product(("cpu", "gpu", "deferred"), repeat=len(order)):
        assigned = []
        times = {"cpu": [], "gpu": []}
        for ident, backend in zip(order, states):
            cpu = offers[ident]
            gpu = gpu_offers.get((ident, h))
            if backend == "gpu" and (
                not gpu
                or (
                    not gpu["within_per_job_max"]
                    and (not review or gpu["reserve_s"] > override_s)
                )
            ):
                break
            reserve = (
                0
                if backend == "deferred"
                else (cpu if backend == "cpu" else gpu)["reserve_s"]
            )
            if backend != "deferred":
                times[backend].append(reserve)
            assigned.append(
                {
                    "id": ident,
                    "backend": backend,
                    "reserve_s": reserve,
                    "expected_worker_s": None
                    if backend == "deferred"
                    else (cpu if backend == "cpu" else gpu)["estimated_worker_s"],
                }
            )
            if backend == "gpu" and review and override_s >= reserve:
                assigned[-1]["reservation_warning_override"] = {
                    "max_seconds": override_s,
                    "evidence": "Prospective cost uses native H256 GPU throughput, original CPU convergence and 25% headroom.",
                    "budget_review": review,
                }
        else:
            gcost = sum(times["gpu"])
            total = gcost + sum(times["cpu"])
            if gcost > gpu_s or total + 5 > total_s:
                continue
            selected = tuple(r["backend"] != "deferred" for r in assigned)
            score = (
                -sum(selected),
                tuple(-int(v) for v in selected),
                total,
                makespan(times["cpu"], times["gpu"]),
                states,
            )
            if best is None or score < best[0]:
                best = (score, assigned, gcost, total)
    if best is None:
        raise ValueError("Even an empty allocation has no quota left")
    score, assigned, gcost, total = best
    return {
        "assignments": assigned,
        "covered": -score[0],
        "conservative_makespan_s": score[3],
        "total_reserved_s": total,
        "gpu_reserved_s": gcost,
        "order": order,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-budget-s", type=float, required=True)
    p.add_argument("--gpu-per-job-warning-override-s", type=int, default=0)
    p.add_argument("--budget-review", default="")
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.gpu_budget_s < 0:
        p.error("GPU allowance cannot be negative")
    if bool(args.gpu_per_job_warning_override_s) != bool(args.budget_review):
        p.error(
            "A bounded warning override and its budget review must be specified together"
        )
    cc = read(ROOT / "data/metadata/g7_controls.json")["rows"]
    rows = {r["id"]: r for r in cc}
    done = [
        r
        for r in cc
        if (job_folder(r, 256) / "result.json").is_file()
        and read(job_folder(r, 256) / "result.json")["status"] == "passed"
    ]
    if args.freeze and (
        not (BASE / "h256_decisions.json").is_file()
        or len(read(BASE / "h256_decisions.json")["rows"]) != len(cc)
    ):
        raise ValueError("All original H256 decisions required")
    capacity = ROOT / "reports/g7_trt_gpu_capacity.json"
    v2 = ROOT / "reports/g7_trt_gpu_capacity_v2.json"
    if v2.is_file():
        capacity = v2
    gpu = (
        read(capacity)
        if capacity.is_file()
        else {"third_eligible": False, "offers": []}
    )
    gpu_offers = (
        {(r["id"], r["H"]): r for r in gpu["offers"]} if gpu["third_eligible"] else {}
    )
    if (
        args.freeze
        and gpu["third_eligible"]
        and any((r["id"], h) not in gpu_offers for r in done for h in (384, 512))
    ):
        raise ValueError(
            "Recompute GPU prices from every terminal H256 CPU trace before sealing"
        )
    left = min(remaining())
    estimates = {h: {r["id"]: forecast(r, h) for r in done} for h in (384, 512)}
    both = {
        h: choose(
            h,
            estimates[h],
            rows,
            gpu_offers,
            left,
            args.gpu_budget_s,
            args.gpu_per_job_warning_override_s,
            args.budget_review,
        )
        for h in (384, 512)
    }
    h = 512 if both[512]["covered"] == len(cc) else 384
    choice = both[h]
    frozen = {
        "schema": "g7-trt-third-backends-v1",
        "selected_H": h,
        **choice,
        "assignments": choice["assignments"]
        + [
            {
                "id": r["id"],
                "backend": "deferred",
                "reserve_s": 0,
                "reason": "H256_unavailable_or_ineligible",
            }
            for r in cc
            if r not in done
        ],
        "all_candidates": both,
        "cpu_forecasts": estimates,
        "gpu_offers": [gpu_offers[k] for k in sorted(gpu_offers)],
        "gpu_h256_parity_eligible": gpu["third_eligible"],
        "gpu_price_file": capacity.relative_to(ROOT).as_posix()
        if capacity.is_file()
        else None,
        "gpu_price_sha256_lf": mac.digest_text(capacity)
        if capacity.is_file()
        else None,
        "available_shared_s": left,
        "authorized_gpu_s": args.gpu_budget_s,
        "reserve_priority_sha256_lf": mac.digest_text(
            ROOT / "data/metadata/g7_trt_reserve_priority.json"
        ),
        "joint_policy_sha256_lf": mac.digest_text(
            ROOT / "data/metadata/g7_trt_joint_policy.json"
        ),
    }
    if args.freeze:
        dest = BASE / "third_backend_assignment.json"
        if dest.exists():
            raise ValueError("Allocation already sealed")
        for r in choice["assignments"]:
            if job_folder(rows[r["id"]], h).exists():
                raise ValueError("Third-grid worker already owns this geometry")
        save(dest, frozen)
    else:
        save(BASE / "joint_pricing_preview.json", frozen)
    print("registered controls with observed H256:", len(done))
    for k, v in both.items():
        print(
            k,
            "covered",
            v["covered"],
            "total",
            v["total_reserved_s"],
            "GPU",
            v["gpu_reserved_s"],
            "conservative wall",
            v["conservative_makespan_s"],
            [(r["id"], r["backend"], r["reserve_s"]) for r in v["assignments"]],
        )


if __name__ == "__main__":
    main()
