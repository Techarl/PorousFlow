"""Validate each Adam v2 label against its image, batch record, PUV and convergence history.

Run scripts/dual_b_data_restore.py first. --index-only creates a preliminary
table in artifacts/dual_b. The final, audited TSV is data/metadata/dual_b_rows.tsv.
"""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from functools import partial
from pathlib import Path

import numpy as np
from audit_adam_fvm import convergence, fields, numeric_csv, physical_flow, read_deck
from dual_b_data_restore import CACHE, CAT, DATA, META, ROOT, verify, write_tsv

CARBON = "rec_729_Permeability"


def counts(items):
    return dict(sorted(Counter(items).items()))


def read_summaries():
    with CAT.open(encoding="utf8") as handle:
        refs = list(csv.DictReader(handle, delimiter="\t"))
    by_folder = defaultdict(dict)
    for r in refs:
        f, n = r["folder"], r["filename"]
        if n in by_folder[f]:
            raise ValueError(f"Duplicate file in {f}: {n}")
        by_folder[f][n] = r
    seen = {
        (r["folder"], r["filename"])
        for r in json.loads((META / "adam_v2_selection.json").read_bytes())["selection"]
    }
    if len(seen) != 16:
        raise ValueError("Unexpected seen pilot identities")
    index = []
    for f, files in sorted(by_folder.items()):
        (summary,) = [r for n, r in files.items() if n.endswith("_Batch.csv")]
        path = DATA / f / summary["filename"]
        if not verify(path, summary):
            raise ValueError(f"Summary digest mismatch in {f}")
        batch = defaultdict(list)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for i, r in enumerate(csv.DictReader(handle), 2):
                batch[int(r["imgNum"])].append((i, r))
        for column in ("K", "RMS"):
            records = [row for matches in batch.values() for _, row in matches]
            fixed = [
                Decimal(row[column])
                for row in records
                if "e" not in row[column].lower() and row[column]
            ]
            finest = min(
                (v.as_tuple().exponent for v in fixed if v.is_finite()), default=0
            )
            for row in records:
                token = row[column]
                exponent = (
                    Decimal(token).as_tuple().exponent
                    if "e" in token.lower()
                    else finest
                )
                row["half_" + column] = float(Decimal("0.5").scaleb(exponent))
        external = f in ("Half1", "Half2", CARBON)
        parent = (
            ("carbon_electrode_reconstruction" if f == CARBON else "aluminum_foam_CT")
            if external
            else ""
        )
        imgs = [n for n in sorted(files) if n.endswith(".jpg")]
        if set(batch) - {int(Path(n).stem) for n in imgs}:
            raise ValueError(f"Unlinked summary IDs in {f}")
        for n in imgs:
            s = Path(n).stem
            geom, puv, conv = (
                files[n],
                files["PUV_" + s + ".csv"],
                files["ConvData_" + s + ".csv"],
            )
            role = (
                ("external_dev" if (f, n) in seen else "external")
                if external
                else "synthetic"
            )
            reasons = []
            matches = batch[int(s)]
            if len(matches) != 1:
                reasons.append(
                    "summary_missing" if not matches else "summary_ambiguous"
                )
            line, raw = matches[0] if len(matches) == 1 else ("", {})
            k = raw.get("K", "")
            if k and not (np.isfinite(float(k)) and float(k) > 0):
                reasons.append("published_K_nonpositive_or_nonfinite")
            if not k:
                reasons.append("published_K_unavailable")
            if not verify(DATA / f / n, geom):
                raise ValueError(f"Geometry digest mismatch in {f}/{s}")
            row = {
                "sample_id": f"{f}/{s}",
                "folder": f,
                "family": parent or f[:-1],
                "parent_id": parent,
                "role": role,
                "release_stem": int(s),
                "geometry_path": f"artifacts/dual_b/raw/{f}/{n}",
                "geometry_sha256": geom["sha256"],
                "puv_filename": puv["filename"],
                "convergence_filename": conv["filename"],
                "summary_filename": summary["filename"],
                "summary_line": line,
                "published_k": k,
                "published_porosity": raw.get("porosity", ""),
                "iterations": raw.get("iter", ""),
                "published_residual": raw.get("RMS", ""),
                "publisher_seconds": raw.get("time", ""),
                "config": (CARBON + "/input.txt")
                if f == CARBON
                else "folder_deck_unavailable",
                "tier": 3 if reasons else 2,
                "reason": "|".join(reasons) or "pending_numerical_audit",
            }
            index.append((row, raw, puv, conv))
    return index


def audit(entry, deck, geometry=None):
    row, summary, puv, conv = entry
    f = row["folder"]
    options = deck if f == CARBON else None
    invalid = [] if row["tier"] != 3 else row["reason"].split("|")
    for ref in (puv, conv):
        if not verify(DATA / f / ref["filename"], ref):
            raise ValueError(f"Release digest mismatch: {f}/{ref['filename']}")
    values = {
        "trace_schema": "",
        "trace_rows": "",
        "active_iterations": "",
        "iter_agrees": "",
        "final_alpha": "",
        "final_mesh": "",
        "final_Qavg": "",
        "observed_change100": "",
        "history_fills_all_rows": "",
        "observed_final_k": "",
        "observed_final_residual": "",
        "final_logged_prior_change": "",
        "change100_lower": "",
        "change100_upper": "",
        "termination": "",
        "continuity_pass": "",
        "geometry_porosity": "",
        "puv_mask_mismatches": "",
        "solid_velocity_pixels": "",
        "center_u_mean_sum": "",
        "face_u_mean_sum": "",
        "port_face_delta": "",
        "port_face_rounding_bound": "",
        "flow_imbalance_resolved": "",
        "port_imbalance_fraction": "",
        "k_over_mean_face_sum": "",
        "reconstructed_k": "",
        "puv_k_consistent": "",
    }
    if summary:
        trace_path = DATA / f / conv["filename"]
        try:
            with trace_path.open(encoding="utf-8-sig") as handle:
                schema = handle.readline().strip()
            values["trace_schema"] = schema
            if schema not in ("iter,K,R,Kchange", "iter,K,R,alpha,mesh,Qavg"):
                raise ValueError("unsupported_trace_schema")
            log = numeric_csv(trace_path, schema)
            # The archived four-column histories include zero padding. Derive
            # actual steps from indices and check the published count separately.
            n = 1 + int(np.count_nonzero(log[:, 0]))
            if not (
                0 < n <= len(log)
                and np.array_equal(log[:n, 0], np.arange(n))
                and not np.any(log[n:] != 0)
            ):
                raise ValueError("invalid_history_indices_or_padding")
            last = log[n - 1]
            values.update(
                trace_rows=len(log),
                active_iterations=n,
                history_fills_all_rows=int(n == len(log)),
                iter_agrees=int(n == int(summary["iter"])),
                observed_final_k=last[1],
                observed_final_residual=last[2],
            )
            if not values["iter_agrees"]:
                invalid.append("summary_iteration_count_disagrees_with_trace")
            if not np.isfinite(log[:n]).all():
                invalid.append("nonfinite_active_history")
            if n > 100 and last[1]:
                values["observed_change100"] = abs(1 - log[n - 101, 1] / last[1])
            if schema.endswith("Qavg"):
                values.update(
                    final_alpha=last[3],
                    final_mesh=last[4],
                    final_Qavg=last[5],
                    termination="unpadded_six_column_trace_without_deck",
                )
            # Several fixed-decimal batch files round the trace's four-digit
            # scientific exports or trim trailing zeros. Use the finest fixed
            # decimal unit actually present across the folder's batch column.
            for column, value in (("K", last[1]), ("RMS", last[2])):
                if float(summary[column]) == value:
                    continue
                batch_half = float(summary["half_" + column])
                if schema.endswith("Qavg"):
                    trace_half = 0.5e-9
                else:
                    trace_half = (
                        0.5 * 10.0 ** (np.floor(np.log10(abs(value))) - 3)
                        if value
                        else 0
                    )
                if abs(float(summary[column]) - value) > (batch_half + trace_half) * (
                    1 + 1e-9
                ):
                    invalid.append("final_" + column + "_disagrees_with_summary")
            if schema.endswith("Kchange"):
                aligned = dict(summary, iter=n, K=last[1], RMS=last[2])
                check = convergence(log, aligned, options)
                interval = check["Kchange_100_interval"] or ["", ""]
                residual_pass = check["continuity_criterion_met"]
                values.update(
                    final_logged_prior_change=check["final_logged_prior_Kchange"],
                    change100_lower=interval[0],
                    change100_upper=interval[1],
                    termination=check["termination_evidence"],
                    continuity_pass="" if residual_pass is None else int(residual_pass),
                )
                if options is None and n == len(log):
                    values["termination"] = (
                        "history_capacity_filled_without_folder_deck"
                    )
                if residual_pass is False:
                    invalid.append("documented_continuity_tolerance_failed")
        except (ValueError, OverflowError, IndexError) as exc:
            invalid.append(str(exc))
    try:
        metrics = fields(
            DATA / f / puv["filename"],
            geometry if geometry is not None else ROOT / row["geometry_path"],
        )
        values.update(
            geometry_porosity=metrics["porosity"],
            puv_mask_mismatches=metrics["mask_mismatches"],
            solid_velocity_pixels=metrics["solid_nonzero_velocity_pixels"],
            center_u_mean_sum=metrics["mean_center_column_U_sum"],
        )
        if (
            summary
            and abs(metrics["porosity"] - float(summary["porosity"])) > 0.00000051
        ):
            invalid.append("image_porosity_summary_disagreement")
        if metrics["mask_mismatches"] or metrics["solid_nonzero_velocity_pixels"]:
            invalid.append("geometry_PUV_disagreement")
        face = metrics["face_reconstruction"]
        if face:
            delta, err = (
                face["outlet_minus_inlet_sum"],
                face["outlet_minus_inlet_abs_error_bound"],
            )
            mean = face["mean_face_sum"]
            if delta is not None:
                values.update(
                    port_face_delta=delta,
                    port_face_rounding_bound=err,
                    flow_imbalance_resolved=int(abs(delta) > err),
                )
            if mean is not None:
                values["face_u_mean_sum"] = mean
                if mean and delta is not None:
                    values["port_imbalance_fraction"] = abs(delta / mean)
                if mean and summary:
                    values["k_over_mean_face_sum"] = float(summary["K"]) / mean
        if options and summary and float(summary["K"]) > 0:
            flow = physical_flow(metrics, options, float(summary["K"]))
            if flow["K_face_reconstructed"] is not None:
                values.update(
                    reconstructed_k=flow["K_face_reconstructed"],
                    puv_k_consistent=int(flow["face_K_interval_overlaps_printed_K"]),
                )
                if not flow["face_K_interval_overlaps_printed_K"]:
                    invalid.append("K_disagrees_with_folder_PUV_formula")
    except (ValueError, ZeroDivisionError, IndexError) as exc:
        invalid.append(str(exc))
    if invalid:
        row.update(tier=3, reason="|".join(invalid))
    elif options is None:
        row.update(tier=2, reason="missing_folder_deck_and_K_calibration")
    elif values["puv_k_consistent"] != 1 or values["flow_imbalance_resolved"] != 0:
        row.update(tier=2, reason="PUV_reconstruction_or_balance_unverified")
    else:
        row.update(tier=1, reason="documented_checks_pass")
    row.update(values)
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index-only", action="store_true")
    args = cli.parse_args()
    index = read_summaries()
    if args.index_only:
        write_tsv(CACHE / "preliminary.tsv", [x[0] for x in index])
        return
    deck = read_deck(DATA / CARBON / "input.txt")
    started = time.monotonic()
    rows = []
    # Keep the numerical audit on at most two CPU workers on the shared machine.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(
            pool.map(partial(audit, deck=deck), index, chunksize=20), 1
        ):
            rows.append(row)
            if i % 300 == 0:
                print("Audited", i, flush=True)
    write_tsv(META / "dual_b_rows.tsv", rows)
    folders = {}
    for folder in sorted({r["folder"] for r in rows}):
        group = [r for r in rows if r["folder"] == folder]
        folders[folder] = {
            "n": len(group),
            "tier": counts(r["tier"] for r in group),
            "reason": counts(r["reason"] for r in group),
            "iterations": counts(r["iterations"] for r in group),
            "stops": counts(r["termination"] for r in group),
            "resolved_port_imbalances": sum(
                r["flow_imbalance_resolved"] == 1 for r in group
            ),
        }
    records = [
        json.loads(s) for s in (CACHE / "network.jsonl").read_text().splitlines()
    ]
    stats = {
        "source": "doi:10.17632/576dvrrsdx.2",
        "role": counts(r["role"] for r in rows),
        "folders": folders,
        "tier_by_role": {
            role: counts(r["tier"] for r in rows if r["role"] == role)
            for role in sorted({r["role"] for r in rows})
        },
        "recorded_http_body_bytes": sum(r.get("received", 0) for r in records),
        "conservative_network_charge": 16384
        + sum(r.get("reserved", 0) for r in records),
        "audit_wall_seconds": round(time.monotonic() - started, 2),
    }
    (ROOT / "reports/dual_b_data.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
