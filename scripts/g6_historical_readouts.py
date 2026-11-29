"""Apply the original slit readout to sampled analytical fields and inspect ID644."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/solver_control"))
import matched_slit as slit


def main():
    n = slit.N
    y = (np.arange(n) - slit.HI) % n + 0.5
    profile = np.where(slit.FLUID[:, 0], slit.G * y * (slit.H - y) / (2 * slit.MU), 0)
    u = np.broadcast_to(profile[:, None], (n, n))
    p = np.broadcast_to((n - 1 - np.arange(n)) * slit.G, (n, n))
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(
            Path(tmp) / "fields.npz", u=u, v=np.zeros_like(p), p=p, rho=np.ones_like(p)
        )
        observed, _ = slit.metrics(Path(tmp), "lbm")
    exact = slit.K + slit.H / (24 * n)
    np.testing.assert_allclose(observed["K"], exact, rtol=1e-12)
    old = json.loads((ROOT / "reports/matched_slit_result.json").read_bytes())["runs"][
        "lbm"
    ]["metrics"]
    with np.load(ROOT / "reports/s5b_B_fixed_horizon/snapshot.npz") as snap:
        solid = snap["solid"]
        rho = snap["rho"]
        dp = snap["pressure_x"][3] - snap["pressure_x"][76]
        values = {
            "drop": float(dp),
            "mean_tap_density_difference": float(3 * dp),
            "direct_density_difference": float(rho[3].mean() - rho[76].mean()),
            "max_active_density_excursion": float(np.max(np.abs(rho[~solid] - 1))),
            "max_active_mach": float(
                np.linalg.norm(snap["velocity"][~solid], axis=-1).max() * np.sqrt(3)
            ),
        }
    np.testing.assert_allclose(
        values["mean_tap_density_difference"],
        values["direct_density_difference"],
        rtol=1e-12,
    )
    result = {
        "historical_matched_slit": {
            "continuum_K": slit.K,
            "cell_sampled_analytic_K": exact,
            "same_operator_K": observed["K"],
            "lbm_K": old["K"],
            "relative_to_sampled": old["K"] / observed["K"] - 1,
            "relative_to_continuum": old["K"] / slit.K - 1,
        },
        "historical_obstacle_644": values,
    }
    (ROOT / "reports/g6_historical_readouts.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
