import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s5a_diagnostics import regions


def test_region_partition_and_interface():
    fill = np.zeros((320, 256))
    fill[32, 2] = 1
    masks = regions(fill)
    np.testing.assert_array_equal(
        sum(a.astype(int) for a in masks.values()), np.ones_like(fill)
    )
    assert masks["buffer"].sum() == 64 * 256
    assert masks["core_adjacent_pore"].sum() == 3
    assert masks["core_other_pore"][33, 3]
    assert masks["core_solid"][32, 2]
    fill[37, 3] = 0.5
    with pytest.raises(ValueError):
        regions(fill)
