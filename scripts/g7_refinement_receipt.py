"""Disclose common-grid pressure and resistance sensitivity and paired gate eligibility."""

import argparse
import math

import numpy as np
from g7_reference_check import compare
from g7_reference_queue import OUT, ROOT, identity, mac, production_rows, read, save


def folder_for(id_, factor):
    if factor == 2:
        return OUT / "labels" / id_
    supplementary = OUT / "train_mesh" / id_ / f"x{factor}-nominal"
    if supplementary.is_dir():
        return supplementary
    return OUT / f"refine{factor}" / id_ / f"x{factor}-nominal"


def native_case(row, level, mask):
    dest = folder_for(row["id"], level)
    r = read(dest / "result.json")
    job = read(dest / "job.json")
    assert r["code"] == identity() and job["mask_sha256"] == row["mask_sha256"]
    assert job["factor"] == level and job["U"] == 1e-6
    out = {
        k: r.get(k)
        for k in (
            "status",
            "fields_sha256",
            "R",
            "Q",
            "Q_command",
            "drop",
            "mach",
            "equivalent_density_excursion",
            "Q_section_range_over_inlet",
            "rss_peak_B",
            "process_wall_s",
        )
    }
    out["folder"] = dest.relative_to(ROOT).as_posix()
    out["id"] = row["id"]
    if not r.get("fields_sha256"):
        return out, None
    assert mac.sha(dest / "fields.npz") == r["fields_sha256"]
    with np.load(dest / "fields.npz") as f:
        assert np.array_equal(f["solid"], np.pad(mask, ((16, 16), (0, 0))))
        p = f["pressure"]
        active = f["active"]
        dp = p[4:12].mean() - p[148:156].mean()
        q = f["Q_faces"][-1]
        np.testing.assert_allclose(
            [dp, q, dp / q], [r["drop"], r["Q"], r["R"]], rtol=1e-9, atol=1e-15
        )
    return out, (p, active, r)


def one(row, expect, frozen_uniform=False):
    id_ = row["id"]
    mask = np.load(ROOT / row["mask_path"])
    assert mac.sha(ROOT / row["mask_path"]) == row["mask_sha256"]
    record = {
        "id": id_,
        "sample_id": id_,
        "split": row["split"],
        "group_id": row["group_id"],
        "family": row["family"],
        "mask_sha256": row["mask_sha256"],
        "levels": {},
        "changes": {},
    }
    values = {}
    passing = []
    pair_ok = []
    for n in (2, 4, 8, 16):
        # The primary x2/x4 mesh trigger used three already registered x8
        # training extremes. Later adaptive outcomes have a separate receipt.
        if (
            frozen_uniform
            and n > 4
            and not (
                n == 8
                and (OUT / "train_mesh" / id_ / "x8-nominal" / "result.json").is_file()
            )
        ):
            continue
        if not (folder_for(id_, n) / "result.json").exists():
            if n <= expect:
                raise ValueError(f"Pending {id_} x{n}")
            continue
        obj, val = native_case(row, n, mask)
        record["levels"][str(n)] = obj
        values[n] = val
        if obj["status"] == "passed":
            passing.append(n)
        if val and values.get(n // 2):
            d = compare(values[n // 2], val)
            both = all(
                record["levels"][str(j)]["status"] == "passed" for j in (n // 2, n)
            )
            d["both_pass_physics"] = both
            d["below_five_percent"] = (
                max(abs(d["R_relative_change"]), d["common_core_relative_L2"]) <= 0.05
            )
            record["changes"][f"{n // 2}_to_{n}"] = d
            if both and d["below_five_percent"]:
                pair_ok.append(n)
    record["finest_available_level"] = max(map(int, record["levels"]))
    record["finest_qualified_physics_level"] = max(passing, default=None)
    record["finest_adjacent_pair_within_gate"] = (
        [pair_ok[-1] // 2, pair_ok[-1]] if pair_ok else None
    )
    return record


def replay_equal(prior, reproduced, field=""):
    """Keep identity and gate outcomes exact across BLAS reduction order."""
    if type(prior) is not type(reproduced):
        return False
    if isinstance(prior, dict):
        return prior.keys() == reproduced.keys() and all(
            replay_equal(prior[k], reproduced[k], k) for k in prior
        )
    if isinstance(prior, list):
        return len(prior) == len(reproduced) and all(
            replay_equal(a, b, field) for a, b in zip(prior, reproduced)
        )
    if isinstance(prior, float):
        if not math.isfinite(prior) or not math.isfinite(reproduced):
            return False
        if field == "common_core_relative_L2":
            # Two norms of identical float64 arrays can differ in a few ULPs
            # across MKL reductions. Both computed Boolean gates are checked
            # separately. All raw solver quantities and fingerprints stay exact.
            return math.isclose(
                prior, reproduced, rel_tol=32 * np.finfo(float).eps, abs_tol=0.0
            )
    return prior == reproduced


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scope", choices=["extremes8", "extremes16", "fit", "all"])
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    args = p.parse_args()
    src = (
        ROOT
        / "data/metadata"
        / ("g7_split_expanded.json" if args.expanded else "g7_split.json")
    )
    rows = production_rows(src)
    expected = 4
    if args.scope.startswith("extremes"):
        expected = 8 if args.scope == "extremes8" else 16
        base = read(
            ROOT
            / "reports"
            / (
                "g7_training_mesh_sensitivity.json"
                if expected == 8
                else "g7_training_mesh_x8.json"
            )
        )
        ids = {
            r["id"]
            for r in base["rows"]
            if max(
                abs(r.get("R_relative_change", 0)), r.get("common_core_relative_L2", 0)
            )
            > 0.05
        }
        rows = [r for r in rows if r["id"] in ids]
    elif args.scope == "fit":
        rows = [r for r in rows if r["split"] in ("train", "dev")]
    elif not (ROOT / "reports/g7_confirmation_lock.json").is_file():
        raise ValueError("Sealed confirmation lock required for locked numeric outputs")
    if args.adaptive and args.scope.startswith("extremes"):
        p.error("Use separate extreme study scope")
    results = [
        one(
            r,
            expected,
            frozen_uniform=(args.scope in ("fit", "all") and not args.adaptive),
        )
        for r in rows
    ]
    if args.scope.startswith("extremes"):
        for item in results:
            item.update(item["changes"][f"{expected // 2}_to_{expected}"])
        dest = ROOT / "reports" / f"g7_training_mesh_x{expected}.json"
    else:
        suffix = ("_expanded" if args.expanded else "") + (
            "_adaptive" if args.adaptive else ""
        )
        dest = ROOT / "reports" / f"g7_reference_refined_{args.scope}{suffix}.json"
    payload = {
        "split_sha256_lf": mac.digest_text(src),
        "code": identity(),
        "purpose": "Sensitivity against finite finer levels, independent physics gates retained; finest qualifying pair requires both solved positive flux and all per-case gates.",
        "rows": results,
    }
    if dest.is_file() and not replay_equal(read(dest), payload):
        raise ValueError(f"Prior published mesh receipt differs: {dest}")
    if not dest.is_file():
        save(dest, payload)
    print(dest.relative_to(ROOT), "rows", len(results))


if __name__ == "__main__":
    main()
