"""Exercise PDF buffer order, inverse directions and the sign of the link ledger."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_s5b_obstacle import link_measure


def test_one_step_pdf_ledger_reads_both_buffers_and_uses_inward_sign():
    # Two fluid cells with one ghost ring, a left inlet, a right outlet and
    # one diagonal reflecting boundary link. Direction ordering is arbitrary.
    stencil = [(0, 0), (-1, 0), (1, 0), (-1, 1), (1, -1)]
    old = np.zeros((4, 3, 5))
    old[1, 1, 1], old[0, 1, 2] = 2, 2.5
    old[2, 1, 2], old[3, 1, 1] = 3, 2.875
    old[1, 1, 3], old[0, 2, 4] = 4, 4
    new = old.copy()
    new[1, 1, 0] += 0.375
    dtype = [("x", int), ("y", int), ("dir", int)]
    link_lists = {}
    for name, idx in (
        ("UBB", (1, 1, 1)),
        ("FixedDensity", (2, 1, 2)),
        ("NoSlip", (1, 1, 3)),
    ):
        boundary = type(name, (), {"inner_or_boundary": True})()
        link_lists[boundary] = np.array([idx], dtype=dtype)
    block = {
        "src": new,
        "tmp": old,
        "indices": SimpleNamespace(boundary_object_to_index_list=link_lists),
    }
    sc = SimpleNamespace(
        boundary_handling=SimpleNamespace(
            _streaming_pattern="pull", _index_array_name="indices", stencil=stencil
        ),
        _lbmKernels=[None],
        _gpu=False,
        data_handling=SimpleNamespace(iterate=lambda **kw: [block]),
        _tmp_arr_name="tmp",
        _pdf_arr_name="src",
        time_steps_run=1000,
    )
    record = link_measure(sc, np.zeros((2, 1), dtype=bool))
    assert record["inward_exchange"] == {
        "UBB": 0.5,
        "FixedDensity": -0.125,
        "NoSlip": 0,
    }
    assert record["fluid_mass_change"] == record["open_exchange"] == 0.375
    assert record["closure_error"] == 0
