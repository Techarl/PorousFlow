"""Audit the released Adam FVM fields and histories on their native image grid."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data/metadata/adam_fvm_reference_v1.json"
RESULT = ROOT / "reports/adam_fvm_numerics.json"


@lru_cache
def verified(path, digest):
    path = ROOT / path
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Release SHA-256 mismatch for {path}")
    return path


def local(ref):
    return verified(ref["path"], ref["sha256"])


def numeric_csv(path, columns):
    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline().strip().split(",")
        if header != columns.split(","):
            raise ValueError(f"Unexpected columns {header} in {path}")
        values = np.loadtxt(handle, delimiter=",", ndmin=2)
    if values.shape[1] != len(header):
        raise ValueError(f"Wrong column count in {path}")
    return values


def summary_row(path, stem):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        found = [(i, row) for i, row in enumerate(csv.DictReader(handle), 2)
                 if int(row["imgNum"]) == int(stem)]
    if len(found) != 1:
        raise ValueError(f"Expected one imgNum {stem} in {path.name}, got {len(found)}")
    return found[0]


def four_digit_interval(value):
    """Perm and R use %1.3e in ConvData. Include half of the last printed digit."""
    if value == 0:
        return 0.0, 0.0
    half = 0.5 * 10.0 ** (np.floor(np.log10(abs(value))) - 3)
    return value - half, value + half


def plateau_interval(old, current):
    """Range of |1-old/current| consistent with two positive four-digit K values."""
    a, b = four_digit_interval(old)
    c, d = four_digit_interval(current)
    if min(a, c) <= 0:
        return None
    lo, hi = a / d, b / c
    return [float(max(0, lo - 1, 1 - hi)), float(max(abs(1 - lo), abs(1 - hi)))]


def convergence(log, summary, options):
    n = int(summary["iter"])
    if not 0 < n <= len(log) or not np.array_equal(log[:n, 0], np.arange(n)):
        raise ValueError("Simulation history indices disagree with folder summary")
    if np.any(log[n:] != 0):
        raise ValueError("Unexpected data after final recorded iteration")
    _, k, residual, prior_change = log[n - 1]
    if (k, residual) != (float(summary["K"]), float(summary["RMS"])):
        raise ValueError("Final K/R disagree with the matching folder summary")
    finite = bool(np.isfinite(log[:n]).all())
    ends_on_check = n > 100 and (n - 1) % 100 == 0
    interval = plateau_interval(log[n - 101, 1], k) if finite and ends_on_check else None
    threshold = 0.001
    if interval is None:
        rounded_support = "unavailable"
    elif interval[1] <= threshold:
        rounded_support = "within_threshold"
    elif interval[0] > threshold:
        rounded_support = "above_threshold"
    else:
        rounded_support = "straddles_threshold"
    residual_pass = None
    hit_cap = None
    if options:
        if len(log) != int(options["MaxIterGlobal"]):
            raise ValueError("Global cap disagrees with allocated trace length")
        hit_cap = n == int(options["MaxIterGlobal"])
        residual_pass = bool(residual <= float(options["ResidualConv"]))
    if not finite:
        stop = "nonfinite_history"
    elif options is None:
        stop = "plateau_signature_without_folder_deck" if ends_on_check and rounded_support in (
            "within_threshold", "straddles_threshold") else "unresolved_without_folder_deck"
    elif residual_pass and hit_cap:
        stop = "residual_threshold_and_global_cap"
    elif residual_pass:
        stop = "residual_threshold"
    elif hit_cap:
        stop = "global_iteration_cap"
    elif ends_on_check and rounded_support in ("within_threshold", "straddles_threshold"):
        stop = "permeability_plateau_inferred_from_loop"
    else:
        stop = "unexplained_by_released_loop"
    return dict(iterations=n, final_index=n - 1, trace_rows=len(log), zero_padding=len(log) - n,
                all_active_values_finite=finite, final_K=float(k), final_R=float(residual),
                final_logged_prior_Kchange=float(prior_change), Kchange_100_interval=interval,
                interval_vs_source_threshold=rounded_support, global_cap_reached=hit_cap,
                continuity_criterion_met=residual_pass, termination_evidence=stop)


def grid(values, shape):
    height, width = shape
    x, y = values[:, 3], values[:, 4]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite PUV or coordinates")
    if (np.any(x != x.astype(int)) or np.any(y != y.astype(int))
            or x.min() < 0 or x.max() >= width or y.min() < 0 or y.max() >= height):
        raise ValueError("Invalid native pixel indices")
    linear = y.astype(int) * width + x.astype(int)
    order = np.argsort(linear)
    if not np.array_equal(linear[order], np.arange(height * width)):
        raise ValueError("Duplicate or missing native coordinates")
    return values[order, :3].T.reshape(3, height, width)


def face_sums(uc, solid):
    """Use u_j+u_(j+1)=2*uc_j with a known zero face at a solid pixel per row.

    With even width, the right-minus-left difference is also identifiable in a
    row without a solid. The two absolute fluxes retain a free alternating mode.
    """
    h, w = uc.shape
    rounding = 0.5e-6 + np.finfo(np.float32).eps * float(np.abs(uc).max())
    left = right = difference = end_error = 0.0
    free_rows = 0
    for cells, mask in zip(uc, solid):
        anchors = np.flatnonzero(mask)
        if anchors.size:
            i, j = int(anchors[0]), int(anchors[-1]) + 1
            a = b = 0.0
            for velocity in cells[:i][::-1]:
                a = 2 * velocity - a
            for velocity in cells[j:]:
                b = 2 * velocity - b
            left += a
            right += b
            difference += b - a
            end_error += 2 * rounding * (i + w - j)
        else:
            free_rows += 1
            if w % 2 == 0:
                difference += 2 * (cells[1::2] - cells[::2]).sum()
                end_error += 2 * rounding * w
    identifiable_difference = not free_rows or w % 2 == 0
    # Sum of all staggered faces = sum of all center values + half of both outer faces.
    mean_sum = (uc.sum() + (left + right) / 2) / (w + 1)
    mean_error = (h * w * rounding + end_error / 2) / (w + 1)
    return dict(rows_without_solid_anchor=free_rows,
                inlet_sum=float(left) if not free_rows else None,
                outlet_sum=float(right) if not free_rows else None,
                outlet_minus_inlet_sum=float(difference) if identifiable_difference else None,
                outlet_minus_inlet_abs_error_bound=float(end_error) if identifiable_difference else None,
                mean_face_sum=float(mean_sum) if not free_rows else None,
                mean_face_sum_abs_error_bound=float(mean_error) if not free_rows else None)


def span(a):
    return [float(np.min(a)), float(np.max(a))]


def fields(path, geometry_path):
    with Image.open(geometry_path) as image:
        solid = np.asarray(image.convert("L")) >= 150
    p, u, v = grid(numeric_csv(path, "P,U,V,x,y"), solid.shape)
    fluid = ~solid
    mask_errors = int(np.count_nonzero((p == 0) != solid))
    solid_velocity = int(np.count_nonzero(solid & ((u != 0) | (v != 0))))
    qs = u.sum(axis=0)
    avg = float(qs.mean())
    # Preserve values by section for future comparisons on exactly this grid.
    face = face_sums(u, solid) if mask_errors == solid_velocity == 0 else None
    w = p.shape[1]
    ends = np.concatenate((p[:, 0][fluid[:, 0]], p[:, -1][fluid[:, -1]]))
    # Compare against the measured port range, allowing one exported pressure digit.
    outside = fluid & ((p < ends.min() - 1e-6) | (p > ends.max() + 1e-6))
    metrics = dict(shape_yx=list(solid.shape), porosity=float(fluid.mean()),
                   mask_mismatches=mask_errors, solid_nonzero_velocity_pixels=solid_velocity,
                   fluid_P=span(p[fluid]), fluid_U=span(u[fluid]), fluid_V=span(v[fluid]),
                   fluid_speed_max=float(np.hypot(u[fluid], v[fluid]).max()),
                   fluid_P_outside_measured_ports_fraction=float(outside.sum() / fluid.sum()),
                   fluid_P_left=span(p[:, 0][fluid[:, 0]]), fluid_P_right=span(p[:, -1][fluid[:, -1]]),
                   center_column_U_sums=qs.tolist(), mean_center_column_U_sum=avg,
                   center_section_span_over_abs_mean=float(np.ptp(qs) / abs(avg)) if avg else None,
                   middle_half_center_span_over_abs_mean=float(np.ptp(qs[w//4:3*w//4]) / abs(avg)) if avg else None,
                   center_right_minus_left_over_abs_mean=float((qs[-1] - qs[0]) / abs(avg)) if avg else None,
                   face_reconstruction=face)
    return metrics


def read_deck(path):
    return dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)


def physical_flow(metrics, options, k):
    if not options:
        return None
    h, w = metrics["shape_yx"]
    length, height = float(options["DomainWidth"]), float(options["DomainHeight"])
    if h != w or length != height or int(options["MeshAmp"]) != 1:
        raise ValueError("Release audit supports the square native carbon grid and deck")
    # Variable types in the released solver matter at 100 - 99.99.
    dp = float(np.float32(options["PL"]) - np.float32(options["PR"]))
    dx, dy = length / w, length / h
    area = dx * dy
    factor = float(options["Visc"]) / (dp * height**2 * dx)
    qc = metrics["mean_center_column_U_sum"] * area
    ff = metrics["face_reconstruction"]
    result = dict(dx_m=dx, face_area_m2=area, delta_p_float32_Pa=dp,
                  Q_center_proxy_m3_s=qc, Q_implied_by_reported_K_m3_s=k / factor,
                  K_center_proxy=qc * factor, K_center_proxy_relative_diff=(qc * factor - k) / k,
                  K_units="dimensionless_normalized_by_domain_area", Q_face_reconstructed_m3_s=None,
                  Q_face_abs_error_bound_m3_s=None, K_face_reconstructed=None,
                  K_face_abs_error_bound=None, face_K_interval_overlaps_printed_K=None)
    if ff and ff["mean_face_sum"] is not None:
        q = ff["mean_face_sum"] * area
        error = ff["mean_face_sum_abs_error_bound"] * area
        klo, khi = four_digit_interval(k)
        result.update(Q_face_reconstructed_m3_s=q, Q_face_abs_error_bound_m3_s=error,
                      K_face_reconstructed=q * factor, K_face_abs_error_bound=error * factor,
                      face_K_interval_overlaps_printed_K=bool((q - error) * factor <= khi
                                                              and (q + error) * factor >= klo))
    return result


def audit(sample):
    stem = sample["stem"]
    folder = sample["folder"]
    if sample["sample_id"] != f"{folder}/{stem}.jpg":
        raise ValueError(f"Sample ID disagrees with folder and stem: {sample['sample_id']}")
    for key, name in (("geometry", f"{stem}.jpg"), ("puv", f"PUV_{stem}.csv"),
                      ("convergence", f"ConvData_{stem}.csv")):
        if Path(sample[key]["path"]).parts[-2:] != (folder, name):
            raise ValueError(f"Invalid {key} join for {sample['sample_id']}")
    summary_path = local(sample["summary"])
    if summary_path.parent.name != folder:
        raise ValueError("Wrong summary folder")
    lineno, row = summary_row(summary_path, stem)
    if sample["input"] and Path(sample["input"]["path"]).parent.name != folder:
        raise ValueError("Input deck belongs to another folder")
    options = read_deck(local(sample["input"])) if sample["input"] else None
    if options and options["OutputName"] != summary_path.name:
        raise ValueError("Deck and summary output name differ")
    conv = convergence(numeric_csv(local(sample["convergence"]), "iter,K,R,Kchange"), row, options)
    metrics = fields(local(sample["puv"]), local(sample["geometry"]))
    porosity_error = abs(metrics["porosity"] - float(row["porosity"]))
    if porosity_error > 0.00000051 or metrics["mask_mismatches"] or metrics["solid_nonzero_velocity_pixels"]:
        raise ValueError(f"Geometry/PUV/porosity disagreement for {sample['sample_id']}")
    flow = physical_flow(metrics, options, conv["final_K"])
    balance = metrics["face_reconstruction"]
    # A bound excluding zero is evidence of a difference even at PUV print precision.
    significant = None
    if balance["outlet_minus_inlet_sum"] is not None:
        significant = abs(balance["outlet_minus_inlet_sum"]) > balance["outlet_minus_inlet_abs_error_bound"]
    return dict(sample_id=sample["sample_id"], parent_id=sample["parent_id"], h5_row=sample["h5_row"],
                summary_line=lineno, publisher_compute_seconds=float(row["time"]),
                summary_porosity_abs_difference=porosity_error,
                source_scope="co_released_carbon_deck_and_code" if options else "foam_folder_deck_and_code_missing",
                convergence=conv, field=metrics, carbon_deck_flow=flow,
                face_imbalance_resolved_above_rounding=bool(significant) if significant is not None else None,
                reference_role="development_diagnostic")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    index = json.loads(args.index.read_bytes())
    frozen = json.loads((ROOT / "data/metadata/adam_v2_selection.json").read_bytes())["selection"]
    expected = [(f"{s['folder']}/{s['filename']}", s["parent_id"], s["sha256"]) for s in frozen]
    actual = [(s["sample_id"], s["parent_id"], s["geometry"]["sha256"]) for s in index["samples"]]
    if actual != expected:
        raise ValueError("Audit index differs from frozen development selection")
    samples = [audit(sample) for sample in index["samples"]]
    result = dict(dataset_id=index["dataset_id"], source=index["source"], index=args.index.name,
                  samples=samples)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Audited {len(samples)} native JPEG/PUV/history/summary joins. Output {args.output}")


if __name__ == "__main__":
    main()
