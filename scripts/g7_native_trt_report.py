"""Verify and compare actual native fixed-density TRT and pressure-outlet MAC fields."""

import argparse
import json

import numpy as np
from g7_native_trt_queue import BASE, OUT, ROOT, SPEC, job_folder, mac, read, save
from g7_reference_check import compare
from g7_refinement_receipt import replay_equal
from g7_trt_joint_execute import gpu_folder, kinetic_result
from threadpoolctl import threadpool_limits


def area_average(a, f):
    return a.reshape(160, f, 128, f, *a.shape[2:]).mean((1, 3))


def value(folder, row, h, kinetic):
    r = kinetic_result(folder) if kinetic else read(folder / "result.json")
    name, digest = (
        ("common_fields.npz", "common_fields_sha256")
        if kinetic
        else ("fields.npz", "fields_sha256")
    )
    if not r.get(digest):
        return r, None
    assert mac.sha(folder / name) == r[digest]
    with np.load(folder / name) as data:
        p, a, s = (data[k] for k in ("pressure", "active", "solid"))
    expected = np.pad(np.load(ROOT / row["mask_path"]), ((16, 16), (0, 0)))
    if mac.sha(ROOT / row["mask_path"]) != row["mask_sha256"] or not np.array_equal(
        s, expected
    ):
        raise ValueError("Native input, axes or material pixels changed")
    np.testing.assert_allclose(p[148:156].mean(), 0.0, atol=1e-15)
    dp = float(p[4:12].mean() - p[148:156].mean())
    if r.get("R") is None or not r.get("Q", 0) > 0:
        return r, None
    np.testing.assert_allclose(
        [dp, dp / r["Q"]], [r["drop"], r["R"]], rtol=1e-9, atol=1e-15
    )
    if kinetic:
        job = read(folder / "job.json")
        if r.get("backend") == "gpu":
            stage = "next" if folder.parent.name.startswith("next-") else "third"
            frozen = BASE / f"{stage}_backend_assignment.json"
            envelope = read(folder / "result.json")
            if mac.sha(frozen) != job["allocation_sha256"]:
                raise ValueError("GPU solve not in final allocation")
            for filename, expected_hash in envelope["files"].items():
                if (
                    not (folder / filename).is_file()
                    or mac.sha(folder / filename) != expected_hash
                ):
                    raise ValueError("GPU payload mismatch: " + filename)

        assert job["protocol_sha256_lf"] == mac.digest_text(SPEC) and job[
            "worker_sha256_lf"
        ] == mac.digest_text(ROOT / "scripts/g7_native_trt_worker.py")
        assert (
            r["mask_sha256"] == row["mask_sha256"]
            and h == r["H"]
            and r["scale"] == h // 32
        )
        assert (
            mac.sha(folder / "fields.npz") == r["fields_sha256"]
            and mac.sha(folder / "history.jsonl") == r["history_sha256"]
        )
        raw = np.load(folder / "fields.npz")
        history = [
            json.loads(line)
            for line in (folder / "history.jsonl").read_bytes().splitlines()
        ]
        try:
            f = h // 128
            S = h // 32
            rho = raw["rho"]
            active = raw["active"]
            assert rho.shape == (5 * h // 4, h) and np.array_equal(active[::f, ::f], a)
            np.testing.assert_array_equal(raw["solid"], s.repeat(f, 0).repeat(f, 1))
            preg = (rho - 1) * S**2 / 3
            gauge = preg[37 * S : 39 * S].mean()
            np.testing.assert_allclose(
                p,
                area_average(np.where(active, preg - gauge, 0), f),
                rtol=1e-9,
                atol=1e-15,
            )
            if r.get("kinetic_status") == "passed":
                assert r["step"] == history[-1]["step"] and history[-1]["streak"] >= 8
                assert all(e["window_pass"] for e in history[-8:])
                g = read(ROOT / "data/metadata/g6_lbm_protocol.json")["gates"]
                for k, threshold in (
                    ("p_change", "field_relative_change"),
                    ("u_change", "velocity_relative_change"),
                    ("mass_change", "relative_mass_change"),
                    ("drop_change", "relative_drop_change"),
                ):
                    assert history[-1]["confirmation"][k] < g[threshold]
            np.testing.assert_allclose(
                raw["face_mass_flux"][-1], r["Q"], rtol=1e-10, atol=1e-15
            )
        finally:
            raw.close()
    return r, (p, a, r)


def paired(coarse, fine):
    _p, a, r = coarse
    _v, b, s = fine
    d = compare(coarse, fine)
    d.update(
        support_symmetric_difference_core_pixels=int(
            np.count_nonzero(a[16:144] != b[16:144])
        ),
        coarser_or_comparator_Q=r["Q"],
        denominator_Q=s["Q"],
        both_pass_physics=r["status"] == "passed" and s["status"] == "passed",
    )
    d["both_below_five_percent"] = bool(
        d["both_pass_physics"]
        and abs(d["R_relative_change"]) <= 0.05
        and d["common_core_relative_L2"] <= 0.05
    )
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    controls = read(ROOT / "data/metadata/g7_controls.json")["rows"]
    parent_config = ROOT / "data/metadata/independent_lbm_v1.json"
    frozen_parent = read(ROOT / "data/metadata/independent_lbm_v1_1.json")[
        "base_config_sha256_lf"
    ]
    if mac.digest_text(parent_config) != frozen_parent:
        raise ValueError("Indirect kinetic solver base configuration changed")
    base = read(parent_config)
    assignment = BASE / "third_backend_assignment.json"
    joint = read(assignment) if assignment.is_file() else {}
    assigned = {v["id"]: v["backend"] for v in joint.get("assignments", [])}
    all_rows = []
    for row in controls:
        id_ = row["id"]
        rec = {
            "id": id_,
            "family": row["family"],
            "mask_sha256": row["mask_sha256"],
            "clearance_native_px": row["metrics"]["128"]["clearance_px"],
            "kinetic_levels": {},
            "trt_adjacent": {},
            "MAC_vs_TRT": {},
        }
        solved = {}
        heights = (128, 256, joint["selected_H"]) if joint else (128, 256, 384, 512)
        for h in heights:
            folder = job_folder(row, h)
            if joint.get("selected_H") == h and assigned.get(id_) == "gpu":
                if folder.exists():
                    raise ValueError("Duplicate height on CPU and GPU")
                folder = gpu_folder(id_, h)
                if folder is None:
                    continue
            if not (folder / "result.json").is_file():
                continue
            r, v = value(folder, row, h, True)
            if r.get("kinetic_status"):
                if r["packages"] != base["packages"]:
                    raise ValueError("Pinned kinetic libraries changed")
                for name, hash_ in r["code_and_protocol_sha256_lf"].items():
                    path = (
                        ROOT
                        / ("data/metadata" if name.endswith(".json") else "scripts")
                        / name
                    )
                    if mac.digest_text(path) != hash_:
                        raise ValueError("Kinetic worker dependency changed: " + name)
            trace = folder / "timing.jsonl"
            timing = [
                json.loads(line)
                for line in (trace.read_bytes().splitlines() if trace.is_file() else [])
            ]
            o = {
                k: r.get(k)
                for k in (
                    "status",
                    "kinetic_status",
                    "step",
                    "process_wall_s",
                    "worker_cap_s",
                    "rss_peak_B",
                    "U",
                    "Q",
                    "Q_command",
                    "Q_center_downstream_tap",
                    "R",
                    "R_center",
                    "drop",
                    "common_equivalent_density_excursion",
                    "common_mach",
                    "fields_sha256",
                    "common_fields_sha256",
                    "history_sha256",
                    "timing_sha256",
                )
            }
            o["folder"] = folder.relative_to(ROOT).as_posix()
            o["backend"] = r.get("backend", "cpu")
            if o["backend"] == "gpu":
                attempts = []
                for evidence in sorted(folder.parent.glob("attempt-*/result.json")):
                    event = read(evidence)
                    attempts.append(
                        {
                            "folder": evidence.parent.relative_to(ROOT).as_posix(),
                            "status": event["status"],
                            "process_wall_s": event["process_wall_s"],
                            "result_sha256": mac.sha(evidence),
                        }
                    )
                o["all_backend_attempts"] = attempts
            o["area_sites_per_update"] = h * h * 5 // 4
            if len(timing) > 1:
                first, end = timing[0], timing[-1]
                dt = (end["elapsed_s"] - first["elapsed_s"]) / (
                    end["step"] - first["step"]
                )
                o["measured_window_s_per_step"] = dt
                o["million_allocated_site_updates_per_s"] = o[
                    "area_sites_per_update"
                ] / (1e6 * dt)
            if r.get("last"):
                o["terminal_gates"] = {
                    k: r["last"].get(k)
                    for k in (
                        "streak",
                        "port_in",
                        "port_out",
                        "link_flux_spread",
                        "mach",
                        "density_excursion",
                        "confirmation",
                    )
                }
            rec["kinetic_levels"][str(h)] = o
            if not v:
                continue
            compared_h = next(reversed(solved), None)
            if compared_h is not None:
                rec["trt_adjacent"][f"{compared_h}_to_{h}"] = paired(
                    solved[compared_h], v
                )
            solved[h] = v
            for mh in sorted({h, 256, 512}):
                mdir = OUT / "controls" / id_ / f"x{mh // 128}-nominal"
                if not (mdir / "result.json").is_file():
                    continue
                _, mv = value(mdir, row, mh, False)
                rec["MAC_vs_TRT"][f"MAC{mh}_vs_TRT{h}"] = paired(mv, v)
        all_rows.append(rec)
    third = BASE / "third_grid_pricing.json"
    if args.final and not (third.exists() and read(third).get("complete")):
        raise ValueError("Complete third-grid decisions first")
    doc = {
        "purpose": "Matched native shapes, nominal velocity, diffusive units and taps; kinetic rho=1 outlet and MAC normal-flow pressure boundary remain separate closures. MAC-minus-TRT and coarser-minus-finer signed R changes use the second argument as denominator. Flux is actually measured in both schemes.",
        "bridge_protocol_sha256_lf": mac.digest_text(SPEC),
        "terminal": args.final,
        "rows": all_rows,
    }
    if joint:
        doc["joint_backend_allocation"] = joint
    doc["indirect_base_configuration"] = {
        "file": parent_config.relative_to(ROOT).as_posix(),
        "sha256_lf": frozen_parent,
        "prior_hash_source": "data/metadata/independent_lbm_v1_1.json",
        "solver": base["solver"],
        "python": base["python"],
        "packages": base["packages"],
    }
    if third.is_file():
        doc["third_grid_decisions"] = read(third)
    if (BASE / "h256_decisions.json").exists():
        doc["h256_decisions"] = read(BASE / "h256_decisions.json")
    if args.final:
        finest = doc["third_grid_decisions"]["selected_H"]
        key = f"256_to_{finest}"
        doc["five_controls_three_level_fixed_density_grid_qualified"] = all(
            r["trt_adjacent"].get(key, {}).get("both_below_five_percent", False)
            for r in all_rows
        )
        doc["observed_final_pair_support"] = [
            r["id"]
            for r in all_rows
            if r["trt_adjacent"].get(key, {}).get("both_below_five_percent")
        ]
        dest = ROOT / "reports/g7_native_trt_bridge.json"
        if dest.is_file() and not replay_equal(read(dest), doc):
            raise ValueError("Sealed kinetic control receipt changed")
        if not dest.is_file():
            save(dest, doc)
    else:
        save(BASE / "progress.json", doc)
    for r in all_rows:
        print(
            r["id"],
            [
                (h, o["status"], o["step"], round(o["process_wall_s"], 1))
                for h, o in r["kinetic_levels"].items()
            ],
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
