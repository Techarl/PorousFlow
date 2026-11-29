"""Reserve physics-only high-resolution work without consulting any model predictions."""

import argparse
from collections import defaultdict

import numpy as np
from g7_reference_queue import OUT, ROOT, mac, production_rows, read, save
from g7_refinement_receipt import folder_for, one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=("fit", "locked", "all"), required=True)
    p.add_argument("--expanded", action="store_true")
    args = p.parse_args()
    split = (
        ROOT
        / "data/metadata"
        / ("g7_split_expanded.json" if args.expanded else "g7_split.json")
    )
    rows = [
        r
        for r in production_rows(split)
        if args.scope == "all"
        or (r["split"] in ("train", "dev")) == (args.scope == "fit")
    ]
    chosen = defaultdict(list)
    for row in rows:
        result = one(row, 4)
        d = result["changes"].get("2_to_4", {})
        if not d.get("both_pass_physics") or d["below_five_percent"]:
            continue
        if (OUT / "train_mesh" / row["id"] / "x8-nominal" / "result.json").exists():
            continue
        chosen[row["split"]].append((row["id"], row))
    for group in chosen.values():
        group.sort(key=lambda r: r[0])
    order = []
    while any(chosen.values()):
        for split_name in sorted(chosen):
            if chosen[split_name]:
                order.append(chosen[split_name].pop(0)[1])
    peak_factors = []
    wall_factors = []
    for fine in sorted((OUT / "train_mesh").glob("*/x8-nominal/result.json")):
        r8 = read(fine)
        r4 = read(fine.parent.parent / "x4-nominal/result.json")
        peak_factors.append(r8["rss_peak_B"] / r4["rss_peak_B"])
        wall_factors.append(r8["process_wall_s"] / r4["process_wall_s"])
    x4 = [read(folder_for(r["id"], 4) / "result.json") for r in order]
    doc = {
        "scope": args.scope,
        "rule": "Both previous levels passed physical gates and one or both numerical responses changed >5 percent. Exclude the three previously measured x8 training extremes. Sort by id within registered split, cycle splits alphabetically. Outcomes of predictors are never consulted.",
        "production_split_sha256_lf": mac.digest_text(split),
        "rows": order,
        "measured_extreme_x8_x4_wall_ratios": wall_factors,
        "measured_extreme_peak_ratios": peak_factors,
        "estimated_total_s_from_median_ratio": float(
            sum(r["process_wall_s"] for r in x4) * np.median(wall_factors)
        ),
        "estimated_total_s_from_max_ratio": float(
            sum(r["process_wall_s"] for r in x4) * max(wall_factors)
        ),
        "max_single_worker_RSS_reservation_B": max(
            [8 * r["rss_peak_B"] for r in x4], default=0
        ),
    }
    path = (
        ROOT
        / "data/metadata"
        / (
            "g7_refine8_"
            + args.scope
            + ("_expanded" if args.expanded else "")
            + ".json"
        )
    )
    # Before confirmation the solver may reserve physics-only work in private
    # runtime storage. Do not disclose affected evaluation IDs to researchers.
    if args.scope != "fit":
        embargo = OUT / "embargo" / path.name
        embargo.parent.mkdir(exist_ok=True, parents=True)
        if embargo.is_file() and read(embargo) != doc:
            raise ValueError("Frozen private enrollment changed")
        if not embargo.is_file():
            save(embargo, doc)
        if not (ROOT / "reports/g7_confirmation_lock.json").is_file():
            print(
                "Embargoed adaptive scope prepared. Estimated worker s (median/max scaling)",
                doc["estimated_total_s_from_median_ratio"],
                doc["estimated_total_s_from_max_ratio"],
                "max single worker reserved bytes",
                doc["max_single_worker_RSS_reservation_B"],
            )
            return
    if path.exists():
        if read(path) != doc:
            raise ValueError("Earlier frozen enrollment differs")
    else:
        save(path, doc)
    print(
        len(order),
        "x8 references",
        doc["estimated_total_s_from_median_ratio"],
        doc["estimated_total_s_from_max_ratio"],
    )


if __name__ == "__main__":
    main()
