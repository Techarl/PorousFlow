"""Regression checks for group-level comparisons and risk/coverage tie handling."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from g6_study_analysis import (
    cluster_interval,
    field_drop_and_misses,
    paired,
    risk_table,
)


def test_bootstrap_clusters_move_related_rows_together():
    lo, hi = cluster_interval([2.0, 2.0, -2.0], ["paired", "paired", "other"])
    assert (lo, hi) == (-2.0, 2.0)
    assert all(np.isnan(cluster_interval([2.0, 2.0], ["one", "one"])))


def test_paired_arm_changes_hold_other_factor_and_seed_constant():
    rows = []
    for seed in (42, 43, 44):
        for i in range(3):
            for sdf in (False, True):
                for eng in (False, True):
                    error = 10 + i + seed / 10 - sdf - 2 * eng
                    rows.append(
                        {
                            "sample_id": str(i),
                            "group_id": str(i),
                            "seed": seed,
                            "population": "test",
                            "material_parent": None,
                            "model": f"fno_{'sdf' if sdf else 'fill'}_{'engineering' if eng else 'base'}",
                            "core_rmse": error,
                            "drop_abs_error": error,
                        }
                    )
    table = paired(pd.DataFrame(rows))
    assert len(table) == 8 and table.consistent_improvement.all()
    np.testing.assert_allclose(table[table.contrast.str.startswith("SDF")].delta, -1)


def test_rank_retention_is_per_geometry():
    a = pd.DataFrame(
        {
            "population": "test",
            "model": "fno_fill_base",
            "sample_id": ["d", "c", "b", "a"],
            "core_rmse": [1, 3, 5, 7],
            "drop_abs_error": [1, 3, 5, 7],
            "spread_drop": [1, 3, 5, 7],
            "spread_core": [7, 5, 3, 1],
            "geometry_distance": 0,
            "range_fraction": 0,
        }
    )
    r = risk_table(a)
    q = r[(r.ranking == "spread_drop") & (r.coverage_actual == 0.5)].iloc[0]
    assert q.n_retained == 2 and q.mean_retained_error == 2 and q.spearman == 1
    assert r[r.ranking == "geometry_distance"].spearman.isna().all()


def test_error_flags_use_development_cutoffs_on_unseen_cases():
    t = pd.DataFrame(
        {
            "population": ["dev"] * 5 + ["test"] * 2,
            "model": "fno_fill_base",
            "sample_id": list("abcdefg"),
            "core_rmse": [0, 1, 2, 3, 4, 8, 3],
            "spread_core": [0, 1, 2, 3, 4, 3, 6],
        }
    )
    for k in ("drop_abs_error", "core_relative_l2", "drop_relative_abs"):
        t[k] = t.core_rmse
    for k in ("spread_drop", "geometry_distance", "range_fraction"):
        t[k] = t.spread_core
    _, flags = field_drop_and_misses(t)
    sub = flags[flags.population == "test"]
    assert (sub.dev_outcome_q75 == 3).all() and (sub.actual_high == 1).all()
    assert (sub.caught == 0).all() and (sub.false_alarm == 1).all()
    assert (sub.worst_missed_id == "f").all()
