import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_adam_fvm import convergence, face_sums, grid, plateau_interval, summary_row


def test_terminal_check_uses_active_rows_and_new_change():
    log = np.zeros((250, 4))
    n = 201
    log[:n] = np.array([np.arange(n), np.ones(n), np.full(n, 0.1), np.full(n, 0.05)]).T
    log[100, 1] = 1.0001
    row = dict(iter=n, K=1, RMS=0.1)
    deck = dict(MaxIterGlobal=len(log), ResidualConv=0.01)
    got = convergence(log, row, deck)
    assert got["zero_padding"] == 49
    assert got["final_logged_prior_Kchange"] == 0.05
    assert got["termination_evidence"] == "permeability_plateau_inferred_from_loop"
    assert not got["continuity_criterion_met"]
    assert convergence(log, row, None)["continuity_criterion_met"] is None
    lo, hi = plateau_interval(0.0004389, 0.0004384)
    assert lo < 0.001 < hi
    log[-1, 2] = 0.4
    with pytest.raises(ValueError, match="after final"):
        convergence(log, row, deck)


def test_known_solid_face_and_free_alternating_mode():
    # Row zero has a solid center between faces 1 and 2. Row one has a
    # free alternating mode which cancels from the end difference for even Nx.
    faces = np.array([[0.01, 0, 0, 0.014, 0.018], [0.01, 0.03, 0.04, 0.02, 0.01]])
    pore_wall = np.array([[False, True, False, False], [False] * 4])
    velocity = (faces[:, :-1] + faces[:, 1:]) / 2
    got = face_sums(velocity[:1], pore_wall[:1])
    assert got["mean_face_sum"] == pytest.approx(faces[0].mean())
    assert got["inlet_sum"] == pytest.approx(faces[0, 0])
    assert got["outlet_sum"] == pytest.approx(faces[0, -1])
    got = face_sums(velocity, pore_wall)
    assert got["rows_without_solid_anchor"] == 1
    assert got["mean_face_sum"] is None
    assert got["outlet_minus_inlet_sum"] == pytest.approx(np.sum(faces[:, -1] - faces[:, 0]))


def test_coordinate_join_and_summary_uniqueness(tmp_path):
    p = np.array([[20, 0, 0, 1, 0], [10, 0, 0, 0, 0]])
    assert grid(p, (1, 2))[0, 0].tolist() == [10, 20]
    p[:, 3] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        grid(p, (1, 2))
    path = tmp_path / "summary.csv"
    path.write_text("imgNum,K\n3,0.1\n3,0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="got 2"):
        summary_row(path, "00003")
