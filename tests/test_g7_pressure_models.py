"""Verify the G7 fixture scales, supervision regions, and bounded amplitude weighting."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from g7_models import Fixture, loss_for


@pytest.mark.parametrize("height", [32, 128])
def test_tap_intervals_buffer_and_linear_readout(height):
    f = Fixture(height)
    solid = np.zeros((f.width, height), dtype=bool)
    solid[f.core.start + 1, :3] = True
    x = f.features(solid)
    assert x.shape == (2, f.width, height)
    assert (x[1][solid] < 0).all() and (x[1][~solid] > 0).all()
    ramp = (
        -torch.arange(f.width, dtype=torch.float64)[None, :, None].expand(1, -1, height)
        / height
    )
    assert float(f.drop(ramp)) == pytest.approx(36 / 32)


def test_supervision_and_amplitude_are_distinct():
    f = Fixture(32)
    true = torch.zeros(2, 40, 32)
    true[:, f.upstream] = torch.tensor([1.0, 10.0])[:, None, None]
    active = torch.ones_like(true, dtype=torch.bool)
    active[:, 5, 0] = False
    pred = true.clone()
    pred[:, 5, 0] += 10
    scale = {"drop_median": 5.0, "mix_floor": 2.0}
    assert loss_for("fill_full", f, pred, true, active, scale) > 0
    assert loss_for("fill_core", f, pred, true, active, scale) == 0
    pred[:, f.upstream] += 1
    assert loss_for("fill_core", f, pred, true, active, scale) == 0
    assert loss_for("fill_drop", f, pred, true, active, scale) == 1
    expected = 0.5 * np.mean([1 + (5 / 2) ** 2, 1 + (5 / 10) ** 2])
    assert float(loss_for("fill_mixed", f, pred, true, active, scale)) == pytest.approx(
        expected
    )
