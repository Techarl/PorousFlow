"""Reconcile terminal physics jobs, verify native common-grid fields, and meter all work."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from g7_reference_queue import ROOT, OUT, read, save, identity, mac, production_rows
from g7_reference_check import checked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--extension-stage", choices=("024", "100"))
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if (
        not args.development
        and not (ROOT / "reports/g7_confirmation_lock.json").is_file()
    ):
        parser.error("Confirmation lock required before publishing locked outcomes")
    meta = ROOT / "data/metadata"
    split = (
        meta / f"g7_split_expanded_{args.extension_stage}.json"
        if args.extension_stage
        else meta / "g7_split_expanded.json"
        if args.expanded
        else meta / "g7_split.json"
    )
    rows = production_rows(split)
    if args.development:
        rows = [r for r in rows if r["split"] in ("train", "dev")]
    assert len(rows) == len({r["id"] for r in rows})
    counts = Counter()
    groups = defaultdict(set)
    records = []
    for row in rows:
        folder = OUT / "labels" / row["id"]
        result = read(folder / "result.json")
        assert (
            read(folder / "job.json")["mask_sha256"] == row["mask_sha256"]
            and result["code"] == identity()
        )
        if result.get("fields_sha256"):
            assert result["fields_sha256"] == mac.sha(folder / "fields.npz")
        rec = dict(
            id=row["id"],
            group_id=row["group_id"],
            split=row["split"],
            status=result["status"],
            process_wall_s=result["process_wall_s"],
            rss_peak_B=result.get("rss_peak_B"),
            fields_sha256=result.get("fields_sha256"),
            mask_sha256=row["mask_sha256"],
        )
        counts[(row["split"], result["status"])] += 1
        groups[row["split"]].add(row["group_id"])
        if result["status"] == "passed":
            checked(folder, np.load(ROOT / row["mask_path"]))
            t = result["trace"][-1]
            assert (
                t["relative_update"] < 1e-8
                and t["divergence"] < 1e-8
                and t["momentum"] < 1e-7
            )
            assert (
                result["mach"] < 0.03 and result["equivalent_density_excursion"] < 0.01
            )
            rec.update(
                **{
                    k: result[k]
                    for k in (
                        "R",
                        "Q",
                        "Q_command",
                        "drop",
                        "mach",
                        "equivalent_density_excursion",
                        "Q_section_range_over_inlet",
                        "stokes_vs_NS_pressure_rel",
                    )
                }
            )
            rec["Q_relative_to_command"] = abs(result["Q"] / result["Q_command"] - 1)
        else:
            rec["terminal_details"] = {
                k: v for k, v in result.items() if k not in ("code", "fields_sha256")
            }
        records.append(rec)
    costs = {}
    for folder in sorted(OUT.iterdir()):
        if folder.is_dir():
            c = [read(p)["process_wall_s"] for p in sorted(folder.rglob("result.json"))]
            if c:
                costs[folder.name] = sum(c)
    if not args.development:
        # The sealed primary receipt replays identically after later refinement.
        # Include actual primary label workers for this allocation plus frozen
        # analytic, bridge, projection, corner, and low-drive control workers.
        controls = {
            "analytic",
            "controls",
            "bridge",
            "projection",
            "corner",
            "failed_train_drive",
        }
        costs = {k: v for k, v in costs.items() if k in controls}
        costs["labels"] = sum(r["process_wall_s"] for r in records)
    p = [r for r in records if r["status"] == "passed"]
    out = dict(
        assigned=len(rows),
        passed=len(p),
        failed=len(rows) - len(p),
        code=identity(),
        states={f"{s}/{k}": v for (s, k), v in counts.items()},
        independent_group_proxies={s: len(g) for s, g in groups.items()},
        seconds_by_job_type=costs,
        prior_cpu_seconds=3969.592,
        total_cpu_seconds_including_prior=3969.592 + sum(costs.values()),
        startup_and_failed_jobs_included=True,
        required_grid=read(ROOT / "reports/g7_reference_qualification.json")[
            "production_factor"
        ],
        maxima_on_passed={
            k: max(r[k] for r in p)
            for k in (
                "mach",
                "equivalent_density_excursion",
                "Q_relative_to_command",
                "Q_section_range_over_inlet",
                "rss_peak_B",
                "stokes_vs_NS_pressure_rel",
            )
        },
        runtime_p50_p95_s=np.quantile(
            [r["process_wall_s"] for r in records], [0.5, 0.95]
        ).tolist(),
        cases=records,
    )
    name = "g7_reference_development" if args.development else "g7_reference_dataset"
    file = ROOT / "reports" / (name + ("_expanded" if args.expanded else "") + ".json")
    if not args.development:
        out["resource_scope"] = (
            "Primary allocation plus initial reference controls and two low-drive diagnostics. See g7_resources.json for separate later mesh-study workers and overlapping stage snapshots."
        )
    out["split_sha256_lf"] = mac.digest_text(split)
    if args.extension_stage or args.expanded:
        active = read(split)["number_extra"]
        save(ROOT / "reports" / f"{name}_expanded_{active:03d}.json", out)
    if not args.extension_stage:
        save(file, out)
    print({k: v for k, v in out.items() if k not in ("cases", "code")})


if __name__ == "__main__":
    main()
