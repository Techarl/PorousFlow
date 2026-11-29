import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s5b_run import CFG, changes, measure, passes


def test_slot_pressure_sign_and_profile():
    length, height = CFG["cases"]["A16"]
    eta = (np.arange(height) + 0.5) / height
    ux = 6e-5 * eta * (1 - eta)
    velocity = np.zeros((length, height, 2))
    velocity[:, :, 0] = ux
    pressure = (
        12
        * CFG["solver"]["nu"]
        * ux.mean()
        * (length - 1 - np.arange(length))
        / height**2
    )
    rho = np.broadcast_to((1 + 3 * pressure)[:, None], velocity.shape[:2])
    m, profile, flux = measure(rho, velocity, np.zeros(rho.shape, dtype=bool), "A16")
    np.testing.assert_allclose(profile, pressure, atol=1e-16)
    assert abs(m["drop_ratio"] - 1) < 1e-10 and m["line_error"] < 1e-10
    assert m["profile_error"] < 0.005 and min(flux) > 0
    state = rho, velocity, m
    diff = changes(state, state)
    assert passes(m, diff)
    assert not passes(dict(m, flux_out=-1), diff)
    assert not passes(m, dict(diff, mass_drift=CFG["gates"]["mass_drift"]))


def test_mesh_failure_prevents_obstacle_worker(tmp_path, monkeypatch):
    import subprocess

    import s5b_run as runner

    calls = []
    monkeypatch.setattr(runner, "version", CFG["packages"].__getitem__)
    monkeypatch.setattr(runner.platform, "python_version", lambda: CFG["python"])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "test")

    def fake_worker(command, **kwargs):
        case = command[-1]
        calls.append(case)
        assert case in ("A16", "A32") and kwargs["timeout"] == 1200
        result = {
            "status": "passed",
            "last": {"drop_ratio": 1 if case == "A16" else 1.1},
        }
        runner.save(Path(command[2]) / "result.json", result)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_worker)
    assert not runner.launch(tmp_path / "example")
    assert calls == ["A16", "A32"]
