import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def slit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/solver_control"))
    return importlib.import_module("matched_slit")


def test_pressure_nodes_set_density_and_zero_transverse_momentum(slit):
    rng = np.random.default_rng(0)
    f = rng.uniform(0.01, 0.1, size=(9, slit.N, slit.N))
    slit.pressure_ends(f, 1.001, 0.999)
    rho, _, uy = slit.fields(f)
    for column, density in [(0, 1.001), (-1, 0.999)]:
        pores = slit.FLUID[:, column]
        np.testing.assert_allclose(rho[pores, column], density, atol=1e-14)
        np.testing.assert_allclose(uy[pores, column], 0, atol=1e-14)


def test_cell_center_export_can_hide_a_face_mass_defect(slit, tmp_path):
    n = slit.N
    fluid = slit.FLUID
    p = np.broadcast_to(np.linspace(slit.DP, 0, n), (n, n))
    u = fluid.astype(float)
    faces = np.tile(np.resize([0.5, 1.5], n + 1), (n, 1)) * fluid[:, :1]
    np.savez(tmp_path / "fields.npz", rho=np.ones_like(p), p=p, u=u, v=0*u, u_face=faces,
             v_face=np.zeros((n + 1, n)))
    values, checks = slit.metrics(tmp_path, "fvm")
    assert values["center_section_mass_spread"] == 0
    assert values["face_section_mass_spread"] > .9
    assert not checks["conservation"]
    assert not checks["native_interior_local_mass"]


def test_incomplete_or_corrupted_run_closes_the_bridge(slit, tmp_path):
    fvm = tmp_path / "fvm"
    fvm.mkdir()
    (fvm / "solver.log").write_text("changed log")
    slit.write_json(fvm / "run.json", {
        "ok": True, "protocol_sha256": slit.text_sha(slit.CONFIG), "files_sha256": {"solver.log": "wrong"}
    })
    result = slit.compare(tmp_path)
    assert not result["bridge_pass"]
    assert result["cross_K_difference_over_analytic"] is None
    assert "hash mismatch" in result["runs"]["fvm"]["verification_failure"]
    assert not result["runs"]["lbm"]["checks"]["verified_run"]
