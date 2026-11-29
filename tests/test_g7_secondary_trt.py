"""CPU-only admission, accounting and paired scoring fixtures; no enrolled panel labels."""

import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g7_secondary_accounting as a
import g7_secondary_queue as q
import g7_secondary_score as s


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), "utf8")


@pytest.fixture
def book(tmp_path, monkeypatch):
    root = tmp_path
    ref = root / "artifacts/g7_reference"
    for k, v in {
        "ROOT": root,
        "REF": ref,
        "ORDERS": ref / "trt_secondary_orders",
        "FORMAL": root / "formal.json",
        "FOLLOW": root / "follow.json",
    }.items():
        monkeypatch.setattr(a, k, v)
    controls = a.read(a.CONTROLS)["rows"]
    native = {root / r["mask_path"]: r["mask_sha256"] for r in a.read(a.PANEL)["rows"]}
    digest = a.sha
    monkeypatch.setattr(
        a, "sha", lambda p, lf=False: native[p] if p in native else digest(p, lf)
    )
    good = {"status": "passed", "kinetic_status": "passed", "process_wall_s": 2.0}
    pair = {
        "R_relative_change": 0.05,
        "common_core_relative_L2": 0.05,
        "both_pass_physics": True,
        "both_below_five_percent": True,
    }
    formal = {
        "terminal": True,
        "bridge_protocol_sha256_lf": a.PHYSICS_HASH,
        "third_grid_decisions": {"complete": True, "selected_H": 384},
        "rows": [
            {
                "id": v["id"],
                "mask_sha256": v["mask_sha256"],
                "kinetic_levels": {str(h): good for h in (128, 256, 384)},
                "trt_adjacent": {"128_to_256": dict(pair), "256_to_384": dict(pair)},
            }
            for v in controls
        ],
    }
    dump(a.FORMAL, formal)
    return a.manifest(), formal


def test_all_five_same_pair_and_real_attempt(book):
    panel, formal = book
    assert a.decision(panel)["pair"] == [128, 256]
    formal["rows"][0]["trt_adjacent"]["128_to_256"]["R_relative_change"] = -0.05001
    formal["rows"][1]["trt_adjacent"]["256_to_384"]["common_core_relative_L2"] = 0.05001
    dump(a.FORMAL, formal)
    assert a.decision(panel)["mode"] == "pending"
    extra = {
        "source_H": 384,
        "selected_H": 512,
        "source_report_sha256_lf": a.sha(a.FORMAL, True),
        "decisions": {"complete": True},
        "rows": [{"id": r["id"]} for r in formal["rows"]],
    }
    dump(a.FOLLOW, extra)
    assert a.decision(panel)["mode"] == "feasibility" and a.decision(panel)["pair"] == [
        256,
        384,
    ]
    extra["rows"][0]["worker"] = {"status": "timeout", "process_wall_s": 30}
    dump(a.FOLLOW, extra)
    gate = a.decision(panel)
    assert gate["mode"] == "feasibility" and gate["pair"] == [384, 512]
    tasks = a.stages(panel, "feasibility", 1, gate["pair"])
    assert [r["id"] for r in tasks.values()] == ["adam-qsgs2-00052"] * 2 + [
        "adam-voronoi1-00229"
    ] * 2
    assert not a.supported(
        formal["rows"][2]["trt_adjacent"]["128_to_256"],
        {"status": "passed", "kinetic_status": "failed"},
        {"status": "passed", "kinetic_status": "passed"},
    )


def budget(available):
    return {
        "numerical_after_reserve_s": available,
        "gpu_after_reserve_s": available,
        "remaining_elapsed_s": available,
        "disk_after_reserve_B": 100000,
        "download_remaining_B": 0,
    }


def test_order_meter_and_fail_closed(book, monkeypatch):
    quote = lambda h: {"H": h, "hard_seconds": 45, "space_B": 100}
    monkeypatch.setattr(q, "priced", quote)
    monkeypatch.setattr(q, "balance", lambda *args: budget(200))
    q.execute("reserve", 2, 0, 0)
    path = a.order_path("production", 2)
    assert not path.exists() and len(list(a.ORDERS.glob("defer-*.json"))) == 1
    monkeypatch.setattr(q, "balance", lambda *args: budget(250))
    q.execute("reserve", 2, 0, 0)
    order = a.checked_order(path)
    initial = path.read_bytes()
    q.execute("reserve", 2, 0, 0)
    assert path.read_bytes() == initial and len(order["stages"]) == 4
    with pytest.raises(ValueError, match="Earlier balanced"):
        q.execute("reserve", 4, 0, 0)
    stage, row = next(iter(order["stages"].items()))
    dest = a.REF / a.SCOPE["production"] / stage / "attempt-001" / "result.json"
    start = order["issued_unix"] + 8
    rec = {
        "status": "timeout",
        "attempt": 1,
        "hard_seconds": 45,
        "stage": stage,
        "sources": {path.name: a.sha(path)},
        "meter_stage": "reference-kinetic-gpu-" + stage,
        "allocation_start": start,
        "launcher_pid": 56789,
        "meter_path": "artifacts/g7_models/gpu_jobs/test.json",
        "process_wall_s": 45.01,
        "secondary_accounting": {
            "mode": "production",
            "prefix": 2,
            "order_sha256_lf": a.sha(path, True),
            **{k: row[k] for k in ("id", "H", "mask_sha256")},
        },
    }
    dump(dest.with_name("dispatch.json"), rec)
    dump(
        a.ROOT / rec["meter_path"],
        {
            "status": "complete",
            "wall_seconds": 45.01,
            "start": start + 0.1,
            "stage": rec["meter_stage"],
            "pid": 56789,
        },
    )
    assert a.verified_production(dest, rec)
    for key, val in (
        ("process_wall_s", 0.8),
        ("stage", "renamed"),
        ("hard_seconds", 3),
        ("allocation_start", start - 10),
    ):
        altered = copy.deepcopy(rec)
        altered[key] = val
        assert not a.verified_production(dest, altered)
    assert not a.verified_production(dest, {"status": "passed"})
    assert not a.verified_production(
        a.REF / a.SCOPE["feasibility"] / stage / "attempt-001" / "result.json", rec
    )
    altered = copy.deepcopy(order)
    altered["stages"][stage]["mask_sha256"] = "wrong"
    dump(path, altered)
    assert not a.verified_production(dest, rec)


def test_mock_central_dispatch_and_resume(book, monkeypatch):
    monkeypatch.setattr(
        q, "priced", lambda h: {"H": h, "hard_seconds": 45, "space_B": 100}
    )
    monkeypatch.setattr(q, "balance", lambda *args: budget(900))
    monkeypatch.setattr(q, "free_physical", lambda: 8 * 1024**3)
    monkeypatch.setattr(q.subprocess, "check_output", lambda *args, **kwargs: "8192")
    launched = []

    def cpu_receipt(stage, retry, reserve):
        assert not retry and reserve == 77
        plan = a.checked_order(q.queue.SPEC)
        folder = q.queue.OUT / stage / "attempt-001"
        setup = time.time()
        meter = a.ROOT / "artifacts/g7_models/gpu_jobs" / (stage + ".json")
        rec = {
            "stage": stage,
            "attempt": 1,
            "status": "passed",
            "exit_code": 0,
            "files": {},
            "hard_seconds": 45,
            "meter_stage": "reference-kinetic-gpu-" + stage,
            "meter_path": meter.relative_to(a.ROOT).as_posix(),
            "meter_kind": "synthetic CPU test",
            "launcher_pid": 23,
            "allocation_start": setup,
            "sources": {q.queue.SPEC.name: a.sha(q.queue.SPEC)},
            "process_wall_s": 2,
        }
        q.queue.save(folder / "dispatch.json", rec)
        assert rec["secondary_accounting"]["id"] == plan["stages"][stage]["id"]
        dump(
            meter,
            {
                "stage": rec["meter_stage"],
                "start": setup + 0.1,
                "pid": 23,
                "wall_seconds": 2,
                "status": "complete",
            },
        )
        q.queue.save(folder / "result.json", rec)
        assert a.verified_production(folder / "result.json", rec)
        launched.append(stage)
        return True

    monkeypatch.setattr(q.queue, "dispatch", cpu_receipt)
    q.execute("reserve", 2, 77, 0)
    with pytest.raises(ValueError, match="two-lane"):
        q.execute("run-next", 2, 77, 0)
    dump(a.REF / "kinetic_gpu_slot_reserved.json", {"fixture": True})
    for _ in range(5):
        q.execute("run-next", 2, 77, 0)
    assert len(set(launched)) == len(launched) == 4
    rows = list(q.g7_resources.solver_charges(a.REF))
    assert (
        len(rows) == 4
        and sum(job["process_wall_s"] for _, job, _ in rows) == 8
        and not any(qual for _, _, qual in rows)
    )
    q.execute("reserve", 4, 77, 0)
    assert len(a.checked_order(a.order_path("production", 4))["stages"]) == 4


def test_terminal_fallback_scoring_retains_failure(book, monkeypatch):
    _, formal = book
    for r in formal["rows"]:
        for change in r["trt_adjacent"].values():
            change["both_below_five_percent"] = False
            change["R_relative_change"] = 0.06
    dump(a.FORMAL, formal)
    dump(
        a.FOLLOW,
        {
            "source_H": 384,
            "selected_H": 512,
            "source_report_sha256_lf": a.sha(a.FORMAL, True),
            "decisions": {"complete": True},
            "rows": [{"id": r["id"]} for r in formal["rows"]],
        },
    )
    monkeypatch.setattr(
        q, "priced", lambda h: {"H": h, "hard_seconds": 45, "space_B": 100}
    )
    monkeypatch.setattr(q, "balance", lambda *args: budget(300))
    q.execute("reserve", 1, 0, 0)
    order = a.checked_order(a.order_path("feasibility", 1))
    profile = np.tile(np.linspace(1.0, 0.0, 160)[:, None], (1, 128))
    active = np.ones_like(profile, dtype=bool)
    p = s.gauged(profile)
    good_id = "adam-qsgs2-00052"

    def synthetic_target(folder, row, h, mode):
        assert mode == "feasibility"
        v = p * (1.3 if h == 384 and row["id"] != good_id else 1.0)
        d = s.FIX.drop(v)
        return "passed", s.Target(
            v, active, s.FIX.imposed_flux, d, d / s.FIX.imposed_flux
        )

    monkeypatch.setattr(s, "trt", synthetic_target)
    for k in order["stages"]:
        dest = a.REF / a.SCOPE["feasibility"] / k / "attempt-001" / "result.json"
        dump(dest, {"status": "passed", "exit_code": 0, "process_wall_s": 1})
    fit = SimpleNamespace(rms_floor=0.01, drop_floor=0.02, resistance_floor=0.03)
    monkeypatch.setattr(s, "load_baselines", lambda: (fit, None, {}))

    def stub(row, *args):
        assert row["id"] == good_id
        for recipe in [*s.RECIPES, "linear_pressure", "pod_pressure"]:
            for seed in s.SEEDS if recipe in s.RECIPES else [0]:
                yield recipe, seed, p, "synthetic", "fixture"

    monkeypatch.setattr(s, "predictions", stub)
    path = a.ROOT / "reports/g7_models/native/evaluation.json"
    lock = a.ROOT / "reports/g7_confirmation_lock.json"
    sel = path.with_name("selection.json")
    dump(lock, {})
    dump(sel, {})
    observed = a.ROOT / "synthetic-MAC" / "256"
    dump(observed / "result.json", {"status": "passed"})
    dump(observed / "job.json", {"factor": 2, "U": 1e-6})
    dump(observed / "fields.npz", {"fixture": True})
    monkeypatch.setattr(
        s,
        "folder_for",
        lambda ident, f: observed if f == 2 else observed.parent / str(f * 128),
    )
    monkeypatch.setattr(
        s,
        "read_case",
        lambda *args: SimpleNamespace(
            pressure=p, active=active, flux=s.FIX.imposed_flux
        ),
    )
    dump(
        path,
        {
            "confirmation_sha256": a.sha(lock, True),
            "selection_sha256": a.sha(sel, True),
            "labels": {"test_porosity": {good_id: a.sha(observed / "fields.npz")}},
        },
    )
    monkeypatch.setattr(s, "EVAL_HASH", a.sha(path, True))
    result = a.ROOT / "replay"
    s.run(1, result)
    df = s.pd.read_csv(result / "coverage.csv").set_index("split")
    assert df.loc["test_porosity", "paired_with_primary_MAC"] == 1
    assert (
        df.loc["test_family", "eligible"] == 0
        and df.loc["test_family", "all_physics_passed"] == 1
    )
    data = s.pd.read_csv(result / "predictions.csv")
    assert data.id.unique().tolist() == [good_id] and set(data.reference) == {
        "TRT256",
        "TRT384",
        "MAC256",
    }
    assert len(s.pd.read_csv(result / "seed_group_effects.csv")) > 0
    for f, d in a.read(result / "receipt.json")["scores_sha256"].items():
        assert a.sha(result / f) == d


def test_known_flux_common_fields_and_seed_group_average():
    active = np.ones((160, 128), bool)
    active[50:55, :10] = False
    profile = np.tile(np.linspace(1, 0, 160)[:, None], (1, 128))
    p = s.gauged(profile, active)
    dp = s.FIX.drop(p)
    target = s.Target(
        p, active, 2 * s.FIX.imposed_flux, dp, dp / (2 * s.FIX.imposed_flux)
    )
    stricter = active.copy()
    stricter[35:45] = False
    fit = SimpleNamespace(rms_floor=1e-9, drop_floor=2.0, resistance_floor=0.01)
    pred = p.copy()
    pred[35:45] = 4.0
    out = s.field_metrics(pred, target, stricter, fit)
    assert out["core_rmse"] == 0 and out["absolute_drop"] == 0 and out["drop_clamped"]
    assert (
        out["reference_R"] * 2 == out["predicted_R"]
        and out["actual_Q"] == 2 * out["model_Q"]
    )
    assert s.field_metrics(pred, target, active, fit)["core_rmse"] > 0
    assert s.discrepancy(target, target)["R_relative_change"] == 0
    members = []
    for i in range(1, 9):
        for typ, offset in [("MAC256", 0.0), ("TRT384", 2.0)]:
            for model, ss in [(k, s.SEEDS) for k in s.RECIPES] + [
                (k, (0,)) for k in ("linear_pressure", "pod_pressure")
            ]:
                for seed in ss:
                    val = float(i) + offset + seed if model == "fill_mixed" else 2.0
                    members.append(
                        {
                            "split": "mock",
                            "id": str(i),
                            "role_rank": i,
                            "group_id": str(i),
                            "comparison": "MAC256_TRT384",
                            "reference": typ,
                            "support": "common",
                            "recipe": model,
                            "seed": seed,
                            **{m: val for m in s.METRICS},
                        }
                    )
    c, ss, groups = s.aggregate(members, [2, 4, 8])

    def pick(rows):
        return [
            r
            for r in rows
            if r["reference"] == "TRT_change_from_MAC"
            and r["contrast"] == "fill_mixed-minus-fill_drop"
            and r["metric"] == "core_rmse"
        ]

    assert {r["delta"] for r in pick(c) + pick(ss)} == {2.0}
    (g,) = [r for r in pick(groups) if r["prefix_per_role"] == 8]
    assert g["contributing_groups"] == 8 and g["low95"] == g["high95"] == 2.0
    assert all(r["low95"] is None for r in pick(groups) if r["prefix_per_role"] < 8)
