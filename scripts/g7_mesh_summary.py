"""Describe fixed-native-mask refinement and selection effects without using model outcomes."""

import argparse
from collections import Counter

import numpy as np
from g7_reference_queue import ROOT, read, save


def group(rows):
    totals = Counter()
    metrics = {}
    for previous, fine in ((2, 4), (4, 8), (8, 16)):
        pair = f"{previous}_to_{fine}"
        present = [r for r in rows if str(fine) in r["levels"]]
        if not present:
            continue
        transitions = Counter(
            (r["levels"][str(previous)]["status"], r["levels"][str(fine)]["status"])
            for r in present
        )
        all_measured = [r["changes"][pair] for r in present if pair in r["changes"]]
        common = [d for d in all_measured if d["both_pass_physics"]]
        simultaneous = [d for d in common if d["below_five_percent"]]
        stat = {}
        for name, key in (
            ("absolute_R_change", "R_relative_change"),
            ("active_core_relative_L2", "common_core_relative_L2"),
        ):
            values = np.abs([d[key] for d in common])
            if values.size:
                stat[name] = dict(
                    zip(
                        ("p50", "p90", "p95", "max"),
                        (float(x) for x in np.quantile(values, [0.5, 0.9, 0.95, 1])),
                    )
                )
        metrics[pair] = {
            "attempted": len(present),
            "measured": len(all_measured),
            "both_pass_physics": len(common),
            "both_within_five_percent": len(simultaneous),
            "statuses": {f"{a}/{b}": n for (a, b), n in sorted(transitions.items())},
            "relative_differences_common_physics_pass": stat,
        }
    totals.update(
        (
            "adjacent_pair_available"
            if r["finest_adjacent_pair_within_gate"]
            else "no_accepted_adjacent_pair"
        )
        for r in rows
    )
    return {
        "attempted": len(rows),
        "finest_pair_counts": dict(totals),
        "refinements": metrics,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scope", choices=("fit", "all"))
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    args = p.parse_args()
    suffix = (
        args.scope
        + ("_expanded" if args.expanded else "")
        + ("_adaptive" if args.adaptive else "")
    )
    path = ROOT / "reports" / ("g7_reference_refined_" + suffix + ".json")
    raw = read(path)
    rows = raw["rows"]
    if (
        args.scope == "all"
        and not (ROOT / "reports/g7_confirmation_lock.json").is_file()
    ):
        raise ValueError("Publish locked data only after the confirmation lock")
    if args.scope == "fit" and any(r["split"] not in ("train", "dev") for r in rows):
        raise ValueError("Development summary cannot include evaluation rows")
    summary = {
        "purpose": "Mesh sensitivity between two finite approximations. Higher levels share the native pixel shape, gauge, domain and inflow. Gate comparison uses outlets and numerical residuals at each level. Percentiles are descriptive on the physics-pass intersection.",
        "source": path.relative_to(ROOT).as_posix(),
        "all": group(rows),
        "by_split": {
            s: group([r for r in rows if r["split"] == s])
            for s in sorted({r["split"] for r in rows})
        },
        "by_family": {
            s: group([r for r in rows if r["family"] == s])
            for s in sorted({r["family"] for r in rows})
        },
    }
    doc = ROOT / "reports" / ("g7_mesh_summary_" + suffix + ".json")
    save(doc, summary)
    print(summary["all"])


if __name__ == "__main__":
    main()
