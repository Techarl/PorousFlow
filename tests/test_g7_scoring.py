"""Regression tests for amplitude independence, actual-flux readout and paired inference."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from g7_amplitude_shape import AmplitudeShape
from g7_scoring import Case, Fixture, SimpleFits, port_active, score


def population():
    fix = Fixture(32, (4, 36), (1, 3), (37, 39), 32e-6)
    cases = []
    for i in range(12):
        solid = np.zeros((40, 32), bool)
        solid[14:18, 4 : 5 + i] = True
        active = port_active(solid, False)
        p = fix.unit_profile(solid) * (i + 1) * 1e-5
        p[20:23] = np.where(active[20:23], p[20:23] + 1e-6 * i, 0)
        meta = dict(
            sample_id=str(i),
            group_id=str(i),
            family="fixture",
            split="train",
            porosity=(~solid[fix.core]).mean(),
            widest_path_clearance_px=2,
        )
        cases.append(Case(meta, solid, active, p, fix.imposed_flux * 0.98))
    return fix, cases


def test_learned_shape_preserves_geometric_drop_without_labels():
    fix, cases = population()
    fit = SimpleFits(cases[:-1], fix)
    model = AmplitudeShape(cases[:-1], fit)
    c = cases[-1]
    p = model.predict(c)
    np.testing.assert_allclose(
        fix.drop(p), fix.drop(fit.predict("geometry_log_ridge_profile", c))
    )
    masked = Case(c.meta, c.solid, c.active, np.full_like(c.pressure, np.nan), np.nan)
    np.testing.assert_array_equal(p, model.predict(masked))


def test_resistance_inference_uses_imposed_flow_and_mse_identity():
    fix, cases = population()
    fit = SimpleFits(cases[:-1], fix)
    c = cases[-1]
    pred = c.pressure * 0.8
    row = score(c, pred, "known", 42, fit)
    assert np.isclose(row["R_pred"], fix.drop(pred) / fix.imposed_flux)
    assert np.isclose(row["R_true"], fix.drop(c.pressure) / c.flux)
    assert np.isclose(row["shape_component_mse"], 0, atol=1e-25)
    np.testing.assert_allclose(row["core_rmse"] ** 2, row["amplitude_component_mse"])


def test_diagonal_point_contact_does_not_create_face_connection():
    block = np.ones((8, 8), bool)
    block[0, 1] = False
    block[1, 2] = False
    assert not port_active(block, False)[1, 2]
    assert port_active(block, True)[1, 2]


def test_group_weighted_fits_are_invariant_to_duplicating_one_training_case():
    fix, cases = population()
    train = cases[:-1]
    duplicate = [*train, train[0], train[0]]
    a = SimpleFits(train, fix, group_equal=True)
    b = SimpleFits(duplicate, fix, group_equal=True)
    assert np.isclose(a.training_weights.sum(), b.training_weights.sum())
    for name in a.names:
        np.testing.assert_allclose(
            a.predict(name, cases[-1]), b.predict(name, cases[-1]), atol=1e-15
        )
    sa, sb = AmplitudeShape(train, a), AmplitudeShape(duplicate, b)
    np.testing.assert_allclose(sa.predict(cases[-1]), sb.predict(cases[-1]), atol=1e-13)


def test_geometry_amplitude_substitution_preserves_negative_drop_residual():
    from g7_hybrid_pressure import replace_linear_amplitude
    fix, cases = population()
    fit = SimpleFits(cases[:-1], fix)
    c = cases[-1]
    unit = np.where(c.active, fix.unit_profile(c.solid), 0)
    residual = np.zeros_like(unit)
    residual[20:22] = 1e-7
    pred = -2e-5 * unit + residual
    out, base = replace_linear_amplitude(pred, c, fit)
    np.testing.assert_allclose(out - base, residual, atol=1e-16)
    assert fix.drop(out) > 0
