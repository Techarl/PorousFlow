"""Pair sealed geometry-only predictions with available MAC and fixed-density TRT controls."""

import itertools
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from g7_native_data import FIX, ROOT, digest, document, read_case
from g7_scoring import port_active
from g7_trt_control_predictions import CONTROLS, OUT, RELEASE, SEAL
from threadpoolctl import threadpool_limits

REF = ROOT / "artifacts/g7_reference"
TRT = REF / "native_trt"
CORE = FIX.core
KINETIC_CONFIG = ROOT / "data/metadata/independent_lbm_v1.json"
KINETIC_CONFIG_SHA256_LF = (
    "35613948b5b6a321855c836bece6b557aaec87a68561c7b4c5049554c566b005"
)


@dataclass
class Target:
    pressure: np.ndarray
    active: np.ndarray
    q: float
    drop: float
    resistance: float


def gauged(field, active=None):
    field = field.astype("f8", copy=False)
    shifted = field - field[slice(*FIX.outlet_tap)].mean(dtype="f8")
    return shifted if active is None else np.where(active, shifted, 0.0)


def rms_metrics(left, right, support):
    p = left[CORE][support[CORE]]
    q = right[CORE][support[CORE]]
    if len(q) == 0:
        raise ValueError("Empty common core")
    e = p - q
    return float(np.sqrt(np.mean(e**2))), float(np.linalg.norm(e) / np.linalg.norm(q))


def ratio(x, y):
    return x / y if y else np.nan


def terminal_records():
    formal_path = ROOT / "reports/g7_native_trt_bridge.json"
    next_path = ROOT / "reports/g7_native_trt_followup.json"
    formal = document(formal_path) if formal_path.is_file() else {}
    if not formal.get("terminal"):
        return {}, {}, {}
    source = {k["id"]: k for k in formal["rows"]}
    extra = document(next_path) if next_path.is_file() else {}
    if extra and extra["source_report_sha256_lf"] != digest(formal_path, text=True):
        raise ValueError("Fourth-grid receipt changed formal references")
    return (
        source,
        extra,
        {
            path.relative_to(ROOT).as_posix(): digest(path, text=True)
            for path in (formal_path, next_path)
            if path.is_file()
        },
    )


def heights(row, certified, fourth):
    key = row["id"]
    ledger256 = TRT / "h256_decisions.json"
    resolution = (
        {r["id"]: r["decision"] for r in document(ledger256)["rows"]}
        if ledger256.is_file()
        else {}
    )
    final = TRT / "third_grid_pricing.json"
    third = document(final) if final.is_file() else {}
    h = third.get("selected_H")
    if h is None:
        levels = [v for v in (384, 512) if any((TRT).glob(f"*/H{v}/result.json"))]
        if len(levels) > 1:
            raise ValueError("Two different uniform third-grid choices found")
        h = levels[0] if levels else None
    stops = {r["id"]: r["decision"] for r in third.get("decisions", [])}
    if key in third.get("H256_ineligible", []):
        stops[key] = "no_eligible_H256"
    slots = [(g, "MAC", "registered", "nominal") for g in (128, 256, 512)] + [
        (128, "TRT", "registered", "nominal"),
        (256, "TRT", resolution.get(key, "not_completed"), "nominal"),
        (h, "TRT", stops.get(key, "not_completed"), "registered_third_grid"),
    ]
    result = [
        (
            *slot,
            certified.get(key, {}).get("kinetic_levels", {}).get(str(slot[0]))
            if slot[1] == "TRT"
            else None,
        )
        for slot in slots
    ]
    if fourth:
        [choice] = [x for x in fourth["rows"] if x["id"] == key]
        result.append(
            (
                fourth["selected_H"],
                "TRT",
                choice["decision"],
                "conditional_fourth_grid",
                choice.get("worker"),
            )
        )
    return result


def check_tags(tags):
    for name, sig in tags.items():
        src = ROOT / ("data/metadata" if name.endswith(".json") else "scripts") / name
        if digest(src, text=True) != sig:
            raise ValueError(f"Changed reference source {name}")


def target(row, height, solver, pending, request, solid, official=None):
    key = row["id"]
    info = {
        "id": key,
        "family": row["family"],
        "source": solver,
        "H": height,
        "request": request,
        "mask_sha256": row["mask_sha256"],
    }
    if height is None:
        return {**info, "status": pending}, None
    path = (
        REF / "controls" / key / f"x{height // 128}-nominal"
        if solver == "MAC"
        else TRT / key / f"H{height}"
    )
    if official:
        path = (ROOT / official["folder"]).resolve()
        if not path.is_relative_to(REF):
            raise ValueError("Unexpected physics archive location")
    elif request == "conditional_fourth_grid":
        return {**info, "status": pending}, None
    info["folder"] = path.relative_to(ROOT).as_posix()
    result = path / "result.json"
    if not result.exists():
        if official:
            raise FileNotFoundError(
                f"Restore the published source for {official['folder']}"
            )
        return {
            **info,
            "status": "in_progress" if (path / "job.json").exists() else pending,
        }, None
    obj = document(result)
    backend = "gpu" if path.is_relative_to(REF / "kinetic_gpu") else "cpu"
    info["reference_backend"] = backend
    if official and (
        official["status"] != obj["status"] or official["backend"] != backend
    ):
        raise ValueError("Published kinetic status or backend mismatch")
    if backend == "gpu":
        if not official:
            raise ValueError("GPU array absent from the formal physical receipt")
        worker = path / "worker.json"
        if not obj.get("numerically_passed") or obj["status"] != "passed":
            return {
                **info,
                "status": obj["status"],
                "result_sha256_lf": digest(result, text=True),
            }, None
        comparison = document(path / "comparison.json")
        job = document(path / "job.json")
        allocation = TRT / (
            "next_backend_assignment.json"
            if request == "conditional_fourth_grid"
            else "third_backend_assignment.json"
        )
        if (
            job["allocation_sha256"] != digest(allocation)
            or not comparison["passed"]
            or comparison["worker_sha256"] != digest(worker)
            or comparison["allocation_sha256"] != job["allocation_sha256"]
        ):
            raise ValueError("Qualified formal GPU scientific receipt changed")
        env = document(path / "environment.json")
        check_tags(env["sources"])
        info.update(
            worker_sha256=digest(worker),
            backend_source_sha256_lf=json.dumps(env["sources"], sort_keys=True),
        )
        obj = document(worker)
    if official and any(
        obj.get(k) != official.get(k)
        for k in ("fields_sha256", "common_fields_sha256", "status")
    ):
        raise ValueError(
            "Different reference field or scientific status in archived registration"
        )
    if obj["id"] != key or obj["mask_sha256"] != row["mask_sha256"]:
        raise ValueError("Source mask mismatch")
    info.update(status=obj["status"], result_sha256_lf=digest(result, text=True))
    job = document(path / "job.json")
    info["job_sha256_lf"] = digest(path / "job.json", text=True)
    if solver == "TRT" and (
        job["row"]["id"] != key
        or job["row"]["mask_sha256"] != row["mask_sha256"]
        or job["H"] != height
    ):
        raise ValueError("Kinetic enrollment mismatch")
    if solver == "MAC" and (
        job["id"] != key or job["factor"] != height // 128 or job["U"] != 1e-6
    ):
        raise ValueError("Unexpected MAC source grid/drive")
    data = path / "fields.npz"
    tags = obj.get("code", obj.get("code_and_protocol_sha256_lf", {}))
    check_tags(tags)
    if obj.get("fields_sha256"):
        if digest(data) != obj["fields_sha256"]:
            raise ValueError("Damaged solver arrays")
        info["fields_sha256"] = obj["fields_sha256"]
    if obj["status"] != "passed":
        return info, None
    if not tags:
        raise ValueError("Passing reference lacks code identities")
    center_q = np.nan
    if solver == "MAC":
        obs = read_case(row, path)
        pressure, active, q = obs.pressure, obs.active, obs.flux
    else:
        common = path / "common_fields.npz"
        if (
            job["protocol_sha256_lf"] != tags["g7_native_trt_protocol.json"]
            or job["worker_sha256_lf"] != tags["g7_native_trt_worker.py"]
            or obj["kinetic_status"] != "passed"
            or obj["H"] != height
            or obj["drive_fraction"] != 1
            or digest(common) != obj["common_fields_sha256"]
        ):
            raise ValueError("Kinetic protocol/field identity mismatch")
        info["common_fields_sha256"] = obj["common_fields_sha256"]
        f = height // 128
        scale = height // 32
        with (
            np.load(common, allow_pickle=False) as a,
            np.load(data, allow_pickle=False) as raw,
        ):
            np.testing.assert_array_equal(a["solid"], solid)
            active = port_active(solid, True)
            np.testing.assert_array_equal(a["active"], active)
            for k, v in (("solid", solid), ("active", active)):
                np.testing.assert_array_equal(raw[k], v.repeat(f, 0).repeat(f, 1))
            rho = raw["rho"]
            params = document(KINETIC_CONFIG)["solver"]
            if digest(KINETIC_CONFIG, text=True) != KINETIC_CONFIG_SHA256_LF:
                raise ValueError("Changed original kinetic setup")
            lu = (rho - params["rho_out"]) / (1 / params["cs2"])
            gauged_lu = np.where(
                raw["active"], lu - lu[37 * scale : 39 * scale].mean(), 0.0
            )
            np.testing.assert_array_equal(gauged_lu, raw["pressure"])
            pressure = (scale**2 * gauged_lu).reshape(160, f, 128, f).mean((1, 3))
            np.testing.assert_array_equal(pressure, a["pressure"])
            q = float(raw["face_mass_flux"][-1]) / params["rho_out"]
            np.testing.assert_array_equal(raw["face_mass_flux"], a["Q_mass_faces"])
            center = np.where(raw["active"], raw["velocity"][:, :, 0], 0.0).sum(1)
            np.testing.assert_array_equal(center, a["Q_center"])
            center_q = float(center[37 * scale : 39 * scale].mean())
            np.testing.assert_allclose(
                center_q, obj["Q_center_downstream_tap"], rtol=1e-12
            )
    p = gauged(pressure, active)
    delta = float(FIX.drop(p))
    np.testing.assert_allclose(
        [q, delta, delta / q, FIX.imposed_flux],
        [obj["Q"], obj["drop"], obj["R"], obj["Q_command"]],
        rtol=1e-9,
        atol=1e-15,
    )
    if not np.isfinite(p).all() or min(q, delta) <= 0:
        raise ValueError("Nonphysical accepted reference")
    info.update(
        active_core_pixels=int(active[CORE].sum()),
        downstream_gauge_before=float(np.mean(pressure[slice(*FIX.outlet_tap)])),
        Q_actual=q,
        Q_imposed=FIX.imposed_flux,
        Q_center_downstream=center_q,
        drop=delta,
        R=delta / q,
        relative_Q_actual_minus_imposed=q / FIX.imposed_flux - 1,
        source_code_sha256_lf=json.dumps(tags, sort_keys=True),
    )
    return info, Target(p, active, q, delta, delta / q)


def score(field, t, m):
    a, r = rms_metrics(field, t.pressure, m)
    dp = FIX.drop(field)
    R = dp / FIX.imposed_flux
    return {
        "core_rmse": a,
        "core_relative_l2": r,
        "predicted_drop": dp,
        "reference_drop": t.drop,
        "signed_drop": dp - t.drop,
        "absolute_drop": abs(dp - t.drop),
        "relative_drop": abs(dp - t.drop) / t.drop,
        "model_Q": FIX.imposed_flux,
        "actual_Q": t.q,
        "predicted_R": R,
        "reference_R": t.resistance,
        "signed_R": R - t.resistance,
        "absolute_R": abs(R - t.resistance),
        "relative_R": abs(R - t.resistance) / t.resistance,
    }


def recipe(key):
    return (
        (key, 0)
        if key in ("linear_pressure", "pod_pressure")
        else (key.rsplit("_", 1)[0], int(key.rsplit("_", 1)[1]))
    )


def compare():
    seal = document(SEAL)
    if (
        digest(RELEASE) != seal["archive_sha256"]
        or digest(CONTROLS, text=True) != seal["source_control_manifest_sha256_lf"]
        or document(ROOT / "reports/g7_confirmation_lock.json")[
            "primary_selection_sha256"
        ]
        != seal["selection_sha256_lf"]
    ):
        raise ValueError("Different predictor or enrollment seal")
    for path, signature in seal["source_sha256_lf"].items():
        if digest(ROOT / path, text=True) != signature:
            raise ValueError(f"Changed prediction source {path}")
    certified, fourth, receipts = terminal_records()
    results = []
    paired = []
    geometry = []
    refs = []
    pair_refs = []
    adjacent = []
    with np.load(RELEASE, allow_pickle=False) as fields:
        controls = document(CONTROLS)["rows"]
        if fields["sample_id"].tolist() != [v["id"] for v in controls]:
            raise ValueError("Wrong geometry order")
        for i, row in enumerate(controls):
            key = row["id"]
            identity = {"id": key, "family": row["family"]}
            mask_path = ROOT / row["mask_path"]
            if digest(mask_path) != row["mask_sha256"]:
                raise ValueError("Modified input")
            solid = np.pad(np.load(mask_path), ((16, 16), (0, 0)))
            mac_support = port_active(solid, False)
            T = {}
            for h, method, pending, requested, official in heights(
                row, certified, fourth
            ):
                meta, t = target(row, h, method, pending, requested, solid, official)
                refs.append(meta)
                if t is not None:
                    T[method, h] = t
            trt_slots = [v for v in refs if v["id"] == key and v["source"] == "TRT"]
            for first, second in itertools.pairwise(trt_slots):
                lo, hi = first.get("H"), second.get("H")
                left, right = T.get(("TRT", lo)), T.get(("TRT", hi))
                row_pair = {
                    **identity,
                    "coarse_H": lo,
                    "fine_H": hi,
                    "requested_stage": second["request"],
                    "coarse_status": first["status"],
                    "fine_status": second["status"],
                    "both_passed": left is not None and right is not None,
                }
                if row_pair["both_passed"]:
                    support = left.active & right.active
                    rmse, relative = rms_metrics(left.pressure, right.pressure, support)
                    change = (left.resistance - right.resistance) / right.resistance
                    row_pair.update(
                        common_core_pixels=int(support[CORE].sum()),
                        core_rmse=rmse,
                        core_relative_l2_vs_finer=relative,
                        signed_R_change_over_finer=change,
                        coarse_R=left.resistance,
                        fine_R=right.resistance,
                        both_within_five_percent=bool(
                            max(abs(change), relative) <= 0.05
                        ),
                    )
                adjacent.append(row_pair)
            common_sets = {}
            for (method, h), trt in T.items():
                if method != "TRT":
                    continue
                for mh in sorted({h, 256, 512}):
                    if ("MAC", mh) not in T:
                        continue
                    mac = T["MAC", mh]
                    common = mac.active & trt.active
                    field_change, relative_field_change = rms_metrics(
                        mac.pressure, trt.pressure, common
                    )
                    tag = "+".join(
                        v
                        for v, b in (
                            ("same_grid", mh == h),
                            ("production_MAC", mh == 256),
                            ("fine_MAC", mh == 512),
                        )
                        if b
                    )
                    pkey = {"TRT_H": h, "MAC_H": mh, "pair_reason": tag}
                    detail = dict(
                        **identity,
                        **pkey,
                        common_core_pixels=int(common[CORE].sum()),
                        mac_only_core=int((mac.active & ~trt.active)[CORE].sum()),
                        trt_only_core=int((trt.active & ~mac.active)[CORE].sum()),
                        reference_core_rmse=field_change,
                        reference_relative_l2_vs_TRT=relative_field_change,
                        TRT_drop=trt.drop,
                        MAC_drop=mac.drop,
                        TRT_Q=trt.q,
                        MAC_Q=mac.q,
                        TRT_R=trt.resistance,
                        MAC_R=mac.resistance,
                        TRT_minus_MAC_drop=trt.drop - mac.drop,
                        TRT_minus_MAC_R=trt.resistance - mac.resistance,
                        TRT_minus_MAC_drop_over_TRT=(trt.drop - mac.drop) / trt.drop,
                        TRT_minus_MAC_R_over_TRT=(trt.resistance - mac.resistance)
                        / trt.resistance,
                    )
                    pair_refs.append(detail)
                    common_sets[h, mh] = (common, detail)
            for f in fields.files:
                if f == "sample_id":
                    continue
                model, seed = recipe(f)
                p = gauged(fields[f][i], mac_support if seed == 0 else None)
                group = dict(**identity, model=model, seed=seed)
                geometry.append(
                    dict(
                        **group,
                        drop=FIX.drop(p),
                        R=FIX.drop(p) / FIX.imposed_flux,
                        Q_imposed=FIX.imposed_flux,
                    )
                )
                for (method, h), t in T.items():
                    results.append(
                        dict(
                            **group,
                            reference=method,
                            H=h,
                            support_pixels=t.active[CORE].sum(),
                            **score(p, t, t.active),
                        )
                    )
                for (h, mh), (common, d) in common_sets.items():
                    mac = score(p, T["MAC", mh], common)
                    trt = score(p, T["TRT", h], common)
                    metrics = {}
                    for k in (
                        "core_rmse",
                        "core_relative_l2",
                        "signed_drop",
                        "absolute_drop",
                        "relative_drop",
                        "signed_R",
                        "absolute_R",
                        "relative_R",
                    ):
                        metrics["MAC_" + k] = mac[k]
                        metrics["TRT_" + k] = trt[k]
                    for k, denom in (
                        ("core_rmse", d["reference_core_rmse"]),
                        ("absolute_drop", abs(d["TRT_minus_MAC_drop"])),
                        ("absolute_R", abs(d["TRT_minus_MAC_R"])),
                    ):
                        metrics["TRT_minus_MAC_" + k] = trt[k] - mac[k]
                        metrics["TRT_error_over_reference_discrepancy_" + k] = ratio(
                            trt[k], denom
                        )
                    for k in ("signed_drop", "signed_R"):
                        metrics[k + "_changes_sign"] = bool(mac[k] * trt[k] < 0)
                    paired.append(
                        dict(
                            **group,
                            TRT_H=h,
                            MAC_H=mh,
                            pair_reason=d["pair_reason"],
                            common_core_pixels=d["common_core_pixels"],
                            **metrics,
                        )
                    )
    for name, data in (
        ("references", refs),
        ("model_hydraulics", geometry),
        ("own_support", results),
        ("reference_pairs", pair_refs),
        ("trt_adjacent_controls", adjacent),
        ("common_support_pairs", paired),
    ):
        pd.DataFrame(data).to_csv(
            OUT / (name + ".csv"), index=False, lineterminator="\n"
        )
    from g7_trt_model_report import report

    report()
    from g7_trt_model_figure import render

    render()
    provenance = {
        "protocol_sha256_lf": digest(
            ROOT / "research/g7_trt_frozen_models.md", text=True
        ),
        "frozen_predictions_sha256": seal["archive_sha256"],
        "scoring_source_sha256_lf": {
            p.name: digest(p, text=True)
            for p in (
                ROOT / "scripts/g7_trt_model_compare.py",
                ROOT / "scripts/g7_trt_model_report.py",
                ROOT / "scripts/g7_trt_model_figure.py",
            )
        },
        "control_figure_sha256": digest(OUT / "reference_discrepancy.png"),
        "published_csv_sha256_lf": {
            x.name: digest(x, text=True) for x in sorted(OUT.glob("*.csv"))
        },
        "assigned_controls": 5,
        "registered_reference_slots": len(refs),
        "scored_reference_slots": sum(x["status"] == "passed" for x in refs),
        "passing_geometry_reference_pairs": len(pair_refs),
        "member_own_support_rows": len(results),
        "member_paired_rows": len(paired),
        "signed_model_hydraulics": len(geometry),
        "terminal_kinetic_source_receipts_sha256_lf": receipts,
        "extended_grid_protocol_sha256_lf": digest(
            ROOT / "research/g7_trt_frozen_model_followup.md", text=True
        ),
        "original_kinetic_configuration_sha256_lf": KINETIC_CONFIG_SHA256_LF,
        "scope": "Five original numerical development controls, reused frozen models; no fits, no solver runs and no external confirmation.",
    }
    (OUT / "evaluation.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        "solver states",
        len(refs),
        "accepted",
        len({(r["id"], r["reference"], r["H"]) for r in results}),
        "individual paired scores",
        len(paired),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        compare()
