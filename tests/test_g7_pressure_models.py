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


@pytest.mark.parametrize("trigger", [False, True])
def test_confirmation_binds_primary_and_conditional_fits(
    tmp_path, monkeypatch, trigger
):
    import g7_export_models as exporter
    from g6_models import json_save, sha, text_sha

    report = tmp_path / "reports/g7_models/native"
    split = tmp_path / "data/metadata/expanded.json"
    json_save(split, {"rows": []})
    monkeypatch.setattr(exporter, "ROOT", tmp_path)
    monkeypatch.setattr(
        exporter, "locations", lambda _: (None, report, split.with_name("base.json"))
    )
    primary = report / "selection.json"
    seal = {
        "train_ids": ["train"],
        "split_path": "data/metadata/expanded.json",
        "split_sha256": text_sha(split),
    }
    json_save(primary, seal)
    weights = tmp_path / "weights"
    weights.write_bytes(b"test")
    baseline = tmp_path / "reports/g7_native_baselines/expanded/fit.json"
    json_save(
        baseline,
        {
            "fit": {"training": {"train": "digest"}},
            "weights": "weights",
            "weights_sha256": sha(weights),
        },
    )
    decision = report / "reference_sensitivity_decision.json"
    json_save(
        decision,
        {
            "selection_sha256": text_sha(primary),
            "test_opened": False,
            "trigger": trigger,
        },
    )
    paired = report.parent / "reference_sensitivity/selection.json"
    if trigger:
        json_save(
            paired,
            {
                "decision_sha256": text_sha(decision),
                "split_sha256": text_sha(split),
                "heldout_fields_read": 0,
            },
        )
    lock = tmp_path / "reports/g7_confirmation_lock.json"
    with pytest.raises(FileNotFoundError):
        exporter.verify_confirmation(seal)
    json_save(
        lock,
        {
            "schema": "g7-confirmation-v1",
            "no_new_confirmation_labels_opened": True,
            "primary_selection_sha256": text_sha(primary),
            "split_sha256": text_sha(split),
            "baseline_fit_sha256": text_sha(baseline),
            "sensitivity_decision_sha256": text_sha(decision),
            "refined_training_selection_sha256": text_sha(paired) if trigger else None,
        },
    )
    assert exporter.verify_confirmation(seal) == text_sha(lock)
    if trigger:
        json_save(paired, {"heldout_fields_read": 1})
    else:
        weights.write_bytes(b"changed")
    with pytest.raises(ValueError):
        exporter.verify_confirmation(seal)
