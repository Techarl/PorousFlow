"""Archive-backed native reference reader and independent geometry, gauge and flux checks."""

import hashlib
import json
from pathlib import Path

import numpy as np
from g7_scoring import Case, Fixture, port_active

ROOT = Path(__file__).resolve().parents[1]
FIX = Fixture(128, (16, 144), (4, 12), (148, 156), 32e-6)


def jread(path):
    return Path(path).resolve().read_text(encoding="utf-8-sig")


def document(path):
    return json.loads(jread(path))


def digest(path, *, text=False):
    if text:
        return hashlib.sha256(
            Path(path).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def selected_split(selection, fallback):
    path = (ROOT / selection.get("split_path", fallback)).resolve()
    if path.parent != (ROOT / "data/metadata").resolve() or digest(path, text=True) != selection["split_sha256"]:
        raise ValueError("The selected split path or digest does not identify a registered local split")
    return path


def read_case(row, folder, *, fix=FIX):
    folder = Path(folder)
    result = document(folder / "result.json")
    if result["status"] != "passed":
        raise ValueError(f"Reference did not qualify {folder}")
    job = document(folder / "job.json")
    path = ROOT / row["mask_path"]
    if (
        result["id"] != row["sample_id"]
        or job["mask_sha256"] != row["mask_sha256"]
        or digest(path) != row["mask_sha256"]
        or result["mask_sha256"] != row["mask_sha256"]
    ):
        raise ValueError(f"Reference geometry identity mismatch {folder}")
    for f, expected in result["code"].items():
        source = ROOT / ("data/metadata" if f.endswith(".json") else "scripts") / f
        if digest(source, text=True) != expected:
            raise ValueError(f"Reference source changed {source}")
    artifact = folder / "fields.npz"
    if digest(artifact) != result["fields_sha256"]:
        raise ValueError(f"Reference bytes changed {artifact}")
    with np.load(artifact, allow_pickle=False) as d:
        p = d["pressure"].astype("f8", copy=False)
        solid = d["solid"]
        active = d["active"]
        flux = d["Q_faces"]
        u = d["velocity"]
    hx = fix.core_bounds[0]
    source_mask = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(solid, np.pad(source_mask, ((hx, hx), (0, 0))))
    np.testing.assert_array_equal(active, port_active(solid, False))
    if (
        p.shape != solid.shape
        or not np.isfinite(p).all()
        or np.any(p[~active] != 0)
        or u.shape != (*solid.shape, 2)
    ):
        raise ValueError("Invalid pressure/velocity support")
    q = float(flux[-1])
    drop = fix.drop(p)
    if not np.isfinite(u).all() or not (flux > 0).all() or drop <= 0:
        raise ValueError("Nonphysical native response")
    np.testing.assert_allclose(flux[0], result["Q_command"], rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(q, result["Q"], rtol=1e-12)
    np.testing.assert_allclose(drop, result["drop"], rtol=1e-11, atol=1e-16)
    np.testing.assert_allclose(drop / q, result["R"], rtol=1e-11)
    np.testing.assert_allclose(
        np.ptp(flux) / flux[0],
        result["Q_section_range_over_inlet"],
        rtol=1e-11,
        atol=1e-16,
    )
    if abs(p[slice(*fix.outlet_tap)].mean()) > max(1e-14, 1e-10 * drop):
        raise ValueError("Invalid downstream gauge")
    if (
        not result["trace"]
        or result["trace"][-1]["momentum"] > 1e-7
        or result["trace"][-1]["divergence"] > 1e-8
    ):
        raise ValueError("Residual gate mismatch")
    stored = row.get("metrics", {}).get("128", {})
    meta = {
        **row,
        "porosity": float((~source_mask).mean()),
        "widest_path_clearance_px": stored.get("clearance_px", row.get("clearance_px")),
    }
    if meta["widest_path_clearance_px"] is None:
        raise ValueError("Missing mask-derived throat descriptor")
    if meta.get("split") == "real_dev":
        meta["split"] = "real_dev/" + meta["family"]
    return Case(meta, solid, active, p, q)
