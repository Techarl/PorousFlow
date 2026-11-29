"""Validate actual face flux, topology, extracted fields and adjacent refinement levels."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from g7_reference_queue import CONTROLS, OUT, ROOT, identity, mac, read, save


def checked(folder, mask):
    rec = read(folder / "result.json")
    if rec["status"] != "passed":
        raise ValueError(f"{folder}: {rec['status']}")
    assert rec["code"] == identity() and rec["fields_sha256"] == mac.sha(
        folder / "fields.npz"
    )
    h = len(mask)
    solid = np.pad(mask, ((h // 8, h // 8), (0, 0)))
    groups, _ = label(~solid)
    active = np.isin(groups, list((set(groups[0]) | set(groups[-1])) - {0}))
    with np.load(folder / "fields.npz") as f:
        np.testing.assert_array_equal(f["solid"], solid)
        np.testing.assert_array_equal(f["active"], active)
        p = f["pressure"]
        assert p.shape == solid.shape and not np.any(p[~active])
        q = f["Q_faces"]
        A = slice(h // 32, 3 * h // 32)
        B = slice(37 * h // 32, 39 * h // 32)
        dp = p[A].mean() - p[B].mean()
        assert abs(p[B].mean()) < 1e-15 and q.min() > 0
        np.testing.assert_allclose(
            [
                dp,
                q[-1],
                dp / q[-1],
                q.ptp() / q[0] if hasattr(q, "ptp") else np.ptp(q) / q[0],
            ],
            [rec["drop"], rec["Q"], rec["R"], rec["Q_section_range_over_inlet"]],
            rtol=1e-9,
            atol=1e-15,
        )
    return p, active, rec


def compare(coarse, fine, span=None):
    p1, a1, r1 = coarse
    p2, a2, r2 = fine
    if span is None:
        span = p2.shape[1]
    mask = a1 & a2
    mask[: span // 8] = False
    mask[9 * span // 8 :] = False
    return dict(
        R_relative_change=(r1["R"] - r2["R"]) / r2["R"],
        drop_relative_change=(r1["drop"] - r2["drop"]) / r2["drop"],
        common_active_core_pixels=int(mask.sum()),
        common_core_relative_L2=mac.relative(p1[mask], p2[mask]),
        core_rmse=float(np.mean((p1[mask] - p2[mask]) ** 2) ** 0.5),
    )


def main():
    rows = read(CONTROLS)["rows"]
    results = {}
    measured = []
    available = []
    for row in rows:
        id_ = row["id"]
        mask = np.load(ROOT / row["mask_path"])
        sets = {}
        for n in (1, 2, 4, 8, 16):
            dest = OUT / "controls" / id_ / f"x{n}-nominal"
            if (dest / "result.json").exists():
                sets[n] = checked(dest, mask)
        available.append(set(sets))
        metrics = {}
        for n, case in sets.items():
            r = case[2]
            measured.append(
                {
                    "id": id_,
                    "level": n,
                    **{
                        k: r[k]
                        for k in (
                            "drop",
                            "Q",
                            "R",
                            "Q_section_range_over_inlet",
                            "mach",
                            "equivalent_density_excursion",
                            "process_wall_s",
                            "rss_peak_B",
                            "fields_sha256",
                            "trace",
                            "backward_euler",
                        )
                    },
                }
            )
            if n // 2 in sets:
                metrics[f"{n // 2}_to_{n}"] = compare(sets[n // 2], case)
        stop = sets[1][2]["backward_euler"][-1]
        assert max(stop.values()) < 1e-7
        half = checked(OUT / "controls" / id_ / "x1-half", mask)
        p, a, r = half
        nom = sets[1]
        rel_half = mac.relative(2 * p[a], nom[0][a])
        ratio = abs(r["R"] / nom[2]["R"] - 1)
        assert max(rel_half, ratio) < 0.02
        results[id_] = dict(
            family=row["family"],
            fixed_shape=metrics,
            half_drive_R_relative=ratio,
            half_drive_p_relative=rel_half,
        )
    common = set.intersection(*available)
    factors = [
        n
        for n in (2, 4, 8)
        if n in common
        and 2 * n in common
        and all(
            max(
                abs(x["fixed_shape"][f"{n}_to_{2 * n}"]["R_relative_change"]),
                x["fixed_shape"][f"{n}_to_{2 * n}"]["common_core_relative_L2"],
            )
            <= 0.05
            for x in results.values()
        )
    ]
    analytic = checked(
        OUT / "analytic/analytic-parabola/x1-nominal", np.zeros((32, 32), bool)
    )[2]
    assert (
        max(analytic["analytic_R_relative"], analytic["analytic_core_relative_L2"])
        < 0.01
    )
    doc = dict(
        qualified=bool(factors),
        production_factor=min(factors) if factors else None,
        code=identity(),
        panel_sha256_lf=mac.digest_text(CONTROLS),
        control_results=results,
        measured_levels=measured,
        comparable_quantities="R and downstream-gauged pressure in H=32, nu=1/6, inlet U=1e-6 common units per unit depth. Finer native area average is denominator. No continuum error estimate.",
        analytical_channel=dict(
            R_relative=analytic["analytic_R_relative"],
            p_core_relative=analytic["analytic_core_relative_L2"],
        ),
    )
    save(ROOT / "reports/g7_reference_qualification.json", doc)
    print("qualified", doc["qualified"], "production factor", doc["production_factor"])
    for id_, d in results.items():
        print(id_, d["fixed_shape"])


if __name__ == "__main__":
    main()
