"""Regenerate the Adam numerical-scale table and replay the 16 previously audited identities."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from dual_b_data_restore import META, ROOT, write_tsv


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--stb", action="store_true", help="Summarize the publisher decoder replay"
    )
    suffix = "_stb" if cli.parse_args().stb else ""
    with (META / f"dual_b_rows{suffix}.tsv").open(encoding="utf8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    index = {r["sample_id"]: r for r in rows}
    if len(index) != 5200:
        raise ValueError("Wrong row coverage")
    pilot = json.loads((ROOT / "reports/adam_fvm_numerics.json").read_bytes())[
        "samples"
    ]
    for r in pilot:
        row = index[Path(r["sample_id"]).with_suffix("").as_posix()]
        if (
            row["role"] != "external_dev"
            or int(row["summary_line"]) != r["summary_line"]
        ):
            raise ValueError("Frozen pilot lineage disagreement")
        for col, old in (
            ("observed_final_k", r["convergence"]["final_K"]),
            ("observed_final_residual", r["convergence"]["final_R"]),
            ("geometry_porosity", r["field"]["porosity"]),
        ):
            if float(row[col]) != old:
                raise ValueError(f"Frozen pilot mismatch {r['sample_id']} {col}")
    folders = []
    for f in sorted({r["folder"] for r in rows}):
        group = [r for r in rows if r["folder"] == f]
        # Include excluded records to make divergent numerical scales visible.
        ratio = np.array(
            [
                float(r["k_over_mean_face_sum"])
                for r in group
                if r["k_over_mean_face_sum"]
            ]
        )
        quantiles = (
            np.quantile(ratio, [0, 0.05, 0.5, 0.95, 1]) if len(ratio) else [""] * 5
        )
        counts = Counter(r["tier"] for r in group)
        folders.append(
            {
                "folder": f,
                "rows": len(group),
                "tier1": counts["1"],
                "tier2": counts["2"],
                "tier3": counts["3"],
                "four_column": sum(
                    r["trace_schema"].endswith("Kchange") for r in group
                ),
                "six_column": sum(r["trace_schema"].endswith("Qavg") for r in group),
                "iterations_disagree": sum(r["iter_agrees"] == "0" for r in group),
                "fills_allocated_history": sum(
                    r["history_fills_all_rows"] == "1"
                    and r["trace_schema"].endswith("Kchange")
                    for r in group
                ),
                "balance_exceeds_print_bound": sum(
                    r["flow_imbalance_resolved"] == "1" for r in group
                ),
                "ratio_identifiable": len(ratio),
                "ratio_min": quantiles[0],
                "ratio_p05": quantiles[1],
                "ratio_median": quantiles[2],
                "ratio_p95": quantiles[3],
                "ratio_max": quantiles[4],
            }
        )
    write_tsv(ROOT / f"reports/dual_b_data_groups{suffix}.tsv", folders)


if __name__ == "__main__":
    main()
