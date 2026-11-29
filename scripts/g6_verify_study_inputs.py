"""Reconstruct registered fields/gates without importing the numerical solver or fitting models."""

import argparse
import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
from g6_check_split import verify as verify_geometry

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
STAGE = ROOT / "artifacts/g6_reference"
SPEC = json.loads((META / "g6_lbm_protocol.json").read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(observed, expected):
    np.testing.assert_allclose(observed, expected, rtol=2e-10, atol=5e-14)


def connected_to_ports(solid):
    """Independent explicit eight-neighbor flood fill, closed y and no x wrapping."""
    nx, ny = solid.shape
    active = np.zeros_like(solid)
    queue = deque()
    for x in [0, nx - 1]:
        for y in range(ny):
            if not solid[x, y]:
                active[x, y] = True
                queue.append((x, y))
    while queue:
        x, y = queue.popleft()
        for i in range(max(0, x - 1), min(nx, x + 2)):
            for j in range(max(0, y - 1), min(ny, y + 2)):
                if not solid[i, j] and not active[i, j]:
                    active[i, j] = True
                    queue.append((i, j))
    return active


def stable(changes):
    gates = SPEC["gates"]
    return all(
        0 <= changes[k] < gates[limit]
        for k, limit in (
            ("mass_change", "relative_mass_change"),
            ("p_change", "field_relative_change"),
            ("u_change", "velocity_relative_change"),
            ("drop_change", "relative_drop_change"),
        )
    )


def audit_job(path, row, scale, drive):
    if not (path / "result.json").exists():
        return "pending"
    r = json.loads((path / "result.json").read_bytes())
    check(
        (r["id"], r["mask_sha256"], r["scale"], r["drive_fraction"])
        == (row["id"], row["mask_sha256"], scale, drive),
        "Wrong geometry or numerical scales",
    )
    for name, expected in r["code_and_protocol_sha256_lf"].items():
        location = META / name if name.endswith(".json") else ROOT / "scripts" / name
        check(
            hashlib.sha256(location.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == expected,
            f"Protocol or implementation digest changed for {name}",
        )
    status = r["status"]
    check(
        status
        in {"passed", "step_limit", "nonfinite", "timeout", "no_face_connected_path"},
        f"Unknown terminal status {status!r}",
    )
    for f, key in (
        ("fields.npz", "fields_sha256"),
        ("history.jsonl", "history_sha256"),
    ):
        if r.get(key):
            check(sha(path / f) == r[key], f"Hash mismatch for {f}")
    if status == "timeout":
        return status
    base = np.load(ROOT / row["mask_path"], allow_pickle=False)
    solid = (
        np.pad(base, ((SPEC["buffers"], SPEC["buffers"]), (0, 0)))
        .repeat(scale, 0)
        .repeat(scale, 1)
    )
    active = connected_to_ports(solid)
    check(
        (solid.sum(), active.sum(), (~solid & ~active).sum())
        == (r["solid_cells"], r["active_cells"], r["sealed_cells"]),
        "Recorded material/active counts disagree",
    )
    if status in {"nonfinite", "no_face_connected_path"}:
        check(not r.get("fields_sha256"), "Ineligible fields registered")
        return status
    trace = [
        json.loads(line) for line in (path / "history.jsonl").read_bytes().splitlines()
    ]
    step = r["step"]
    window = SPEC["window"] * scale**2
    check(
        [v["step"] for v in trace] == list(range(window, step + 1, window)),
        "History schedule",
    )
    last = trace[-1]
    check(last == r["last"], "Terminal result disagrees with monitor")
    g = SPEC["gates"]
    streak = 0
    c = SPEC["confirmation_windows"]
    needed = c + SPEC["consecutive_windows"]
    first_pass = None
    for i, v in enumerate(trace):
        ledger = v["link_ledger"]
        exchange = ledger["inward_exchange"]
        close(ledger["open_exchange"], exchange["UBB"] + exchange["FixedDensity"])
        close(
            ledger["closure_error"],
            ledger["fluid_mass_change"] - sum(exchange.values()),
        )
        close(
            [v["port_in"], v["port_out"]], [exchange["UBB"], -exchange["FixedDensity"]]
        )
        if i:
            close(
                v["changes"]["mass_change"], abs(v["mass"] / trace[i - 1]["mass"] - 1)
            )
            close(
                v["changes"]["drop_change"],
                abs(v["drop"] - trace[i - 1]["drop"])
                / max(abs(trace[i - 1]["drop"]), 1e-30),
            )
        if i >= c:
            close(
                v["confirmation"]["mass_change"],
                abs(v["mass"] / trace[i - c]["mass"] - 1),
            )
            close(
                v["confirmation"]["drop_change"],
                abs(v["drop"] - trace[i - c]["drop"])
                / max(abs(trace[i - c]["drop"]), 1e-30),
            )
        # With positive inlet, flux span <2% of inlet implies every section is positive.
        good = (
            v["port_in"] > 0
            and v["drop"] > 0
            and v["link_flux_spread"] < g["face_flux_range_over_inlet"]
            and v["mach"] < g["peak_mach"]
            and v["density_excursion"] < g["relative_density_excursion"]
            and abs(ledger["closure_error"]) < g["link_ledger_absolute_closure"]
            and stable(v["changes"])
        )
        check(v["window_pass"] == good, "Window gate disagrees")
        streak = streak + 1 if good and v["step"] >= SPEC["min_steps"] * scale**2 else 0
        check(streak == v["streak"], "Consecutive interval count disagrees")
        if first_pass is None and streak >= needed and stable(v["confirmation"]):
            first_pass = v["step"]
    if status == "passed":
        check(first_pass == step, "Accepted before/after frozen termination rule")
    else:
        check(
            first_pass is None and step == SPEC["max_steps"] * scale**2,
            "Incorrect step limit",
        )
    taps = [slice(a * scale, b * scale) for a, b in SPEC["taps_x"]]
    with np.load(path / "fields.npz", allow_pickle=False) as f:
        rho, u, face = f["rho"], f["velocity"], f["face_mass_flux"]
        check(
            np.array_equal(solid, f["solid"]) and np.array_equal(active, f["active"]),
            "Grid differs from input",
        )
        check(
            rho.shape == solid.shape
            and u.shape == (*solid.shape, 2)
            and face.shape == (solid.shape[0] + 1,),
            "Unexpected native tensor shapes",
        )
        check(
            np.isfinite(rho[active]).all()
            and np.isfinite(u[active]).all()
            and np.isfinite(face).all(),
            "Nonfinite accepted field",
        )
        p_lattice = (rho - SPEC["rho_reference"]) / 3
        p = np.where(active, p_lattice - p_lattice[taps[-1]].mean(), 0)
        close(p, f["pressure"])
        close(p_lattice, f["pressure_lattice"])
        close(p[taps[-1]].mean(), 0)
        drop = p[taps[0]].mean() - p[taps[-1]].mean()
        close(last["drop"], drop)
        close(last["mass"], rho[active].sum())
        close(last["density_excursion"], np.abs(rho[active] - 1).max())
        close(last["mach"], np.linalg.norm(u[active], axis=1).max() * np.sqrt(3))
        q = np.where(active, rho * u[..., 0], 0).sum(axis=1)
        close(q, f["mass_flux_x"])
        close(face[[0, -1]], [last["port_in"], last["port_out"]])
        close(np.ptp(face) / max(abs(face[0]), 1e-30), last["link_flux_spread"])
        close(np.ptp(q) / max(abs(q[0]), 1e-30), last["macro_all_relative"])
        close(abs(q[0] - q[-1]) / max(abs(q[0]), 1e-30), last["macro_ports_relative"])
        if status == "passed":
            check(face.min() > 0 and drop > 0, "Wrong terminal flux/drop sign")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("controls", "development", "all"), default="controls"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "all":
        seal_path = ROOT / "reports/g6_models/selection.json"
        evaluation_path = ROOT / "reports/g6_models/evaluation.json"
        if not seal_path.exists() or not evaluation_path.exists():
            parser.error("Locked rows open only after sealed evaluation is recorded")
        seal = json.loads(seal_path.read_bytes())
        evaluation = json.loads(evaluation_path.read_bytes())
        seal_digest = hashlib.sha256(
            seal_path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        check(
            seal.get("all_development_selection_finished") is True
            and seal.get("heldout_labels_opened") == 0
            and evaluation.get("seal") == seal_digest,
            "Selection/evaluation hash mismatch",
        )
    geometry = verify_geometry()
    if args.stage == "controls":
        rows = json.loads((META / "g6_reference_geometries.json").read_bytes())["rows"]
        jobs = [
            (STAGE / "controls" / r["id"] / name, r, scale, drive)
            for r in rows
            for name, scale, drive in [
                ("nominal", 1, 1),
                ("half", 1, 0.5),
                ("fine", 2, 1),
            ]
        ]
    else:
        rows = json.loads((META / "g6_split.json").read_bytes())["rows"]
        if args.stage == "development":
            rows = [r for r in rows if r["split"] in {"train", "dev"}]
        jobs = [(STAGE / "labels" / r["id"], r, 1, 1) for r in rows]
    checked = []
    for path, row, scale, drive in jobs:
        try:
            status = audit_job(path, row, scale, drive)
        except Exception as exc:
            raise ValueError(f"Failed integrity audit for {path}: {exc}") from exc
        checked.append(
            {
                "id": row["id"],
                "split": row.get("split", "control"),
                "scale": scale,
                "drive": drive,
                "status": status,
            }
        )
    by_status = dict(Counter(r["status"] for r in checked))
    if args.stage == "all":
        audited = {
            r["id"]: sha(STAGE / "labels" / r["id"] / "fields.npz")
            for r in checked
            if r["status"] == "passed" and r["split"] != "train"
        }
        check(
            audited == evaluation["label_sha256"],
            "Evaluation used missing/different references",
        )
    report = {
        "stage": args.stage,
        "split_sha256_lf": geometry["split_sha256_lf"],
        "verified_raw_and_mask_pairs": geometry["verified_images"],
        "overlapping_units": geometry["count_crossing_split"],
        "status_counts": by_status,
        "rows": checked,
        "scope": "Recomputes active cells, fields, gauging, tap, macro flux, final face range/ports, link bookkeeping and temporal gate decisions. Full PDF buffers and historical fields are not archived; transported interior-face values and historical field norms are verified as recorded diagnostics.",
    }
    path = args.output or ROOT / "reports" / f"g6_input_verification_{args.stage}.json"
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(args.stage, by_status)


if __name__ == "__main__":
    main()
