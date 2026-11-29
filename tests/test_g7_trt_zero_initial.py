"""Dimensional and unchanged v1 boundaries, without constructing a solver."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g7_trt_v2_comparison as check


def row(step, dp):
    d = {
        "p_change": 0.0,
        "u_change": 0.0,
        "mass_change": 0.0,
        "drop_change": abs(dp) / 1e-30,
    }
    return {"step": step, "drop": dp, "confirmation": d, "changes": d}


ZERO = {
    "step": 0,
    "upstream_rho_range": [1.0, 1.0],
    "downstream_rho_range": [1.0, 1.0],
    "upstream_pressure": 0.0,
    "downstream_pressure": 0.0,
    "drop": 0.0,
}


@pytest.mark.parametrize(
    ("base", "delta", "expected"),
    [
        (1.25e-5, 2.15e-19, True),
        (1.25e-5, 2e-12, False),
        (1e-10, 5e-14, False),
        (1e-10, 1e-15, True),
        (0.0, 1e-16, False),
    ],
)
def test_both_dimensional_limits(base, delta, expected):
    a, b = row(160000, base), row(160000, base + delta)
    z = row(32000, 0.6 * base)
    result = check.dimensional(a, b, ZERO, ZERO, z, z)
    assert result["passed"] is expected
    if expected and delta > 0:
        assert result["original_ratio_absolute_difference"] > 1e-4


def test_near_zero_nonzero_and_later_windows_stay_on_v1():
    z = row(32000, 1e-5)
    a = row(160000, 1.5e-5)
    assert check.dimensional(a, a, {**ZERO, "drop": 1e-40}, ZERO, z, z) is None
    assert (
        check.dimensional(row(192000, 1e-5), row(192000, 1e-5), ZERO, ZERO, z, z)
        is None
    )
    broken = row(160000, 1.5e-5)
    broken["confirmation"]["drop_change"] *= 1.01
    assert check.dimensional(a, broken, ZERO, ZERO, z, z) is None
    b = row(160000, 1.5e-5)
    # With a genuine branch change even a dimensionally tiny residual cannot pass.
    a = row(160000, 0.0)
    b = row(160000, 1e-32)
    assert not check.dimensional(a, b, ZERO, ZERO, z, z)["passed"]
