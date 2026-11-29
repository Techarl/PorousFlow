"""Small manufactured examples for the unified-reference evaluation protocol."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from g6_models import (
    SHAPE,
    feature_tensor,
    loss_function,
    near_wall,
    outlet_gauge,
    tap_drop,
)
from g6_models_evaluate import metric_row


def test_features_and_wall_geometry():
    solid = np.zeros(SHAPE, dtype=bool)
    solid[20, 10] = True
    features = feature_tensor(solid).numpy()
    assert features[1, 20, 10] == -1 / 32 and features[1, 20, 11] == 1 / 32
    assert features[1, 15, 0] == 1 / 32 and features[1, 0, 15] > 1 / 32
    assert near_wall(solid)[20, 11] and not near_wall(solid)[20, 10]


def test_fixed_taps_gauge_and_masked_metrics():
    p = torch.arange(40, dtype=torch.float64).unsqueeze(1).expand(SHAPE)
    zero = outlet_gauge(p)
    assert torch.equal(zero, outlet_gauge(p + 20))
    assert tap_drop(zero) == -36
    solid = np.zeros(SHAPE, dtype=bool)
    solid[20, 20] = True
    delta = zero.clone()
    delta[20, 20] += 3
    meta = {
        "sample_id": "example",
        "group_id": "example",
        "family": "example",
        "split": "dev",
        "porosity": 0.9,
    }
    measured = metric_row(
        meta,
        delta.numpy(),
        zero.numpy(),
        ~solid,
        solid,
        {"weak_drop_floor": 0.1, "p_train_min": -40, "p_train_max": 40},
    )
    assert (
        measured["core_rmse"] == 0
        and measured["drop_error"] == 0
        and measured["full_rmse"] > 0
    )
    assert (
        loss_function(delta[None], zero[None], torch.from_numpy(~solid)[None], True)
        == 0
    )
    assert (
        loss_function(delta[None], zero[None], torch.from_numpy(~solid)[None], False)
        > 0
    )


def test_scalar_weak_drop_and_field_unavailable():
    solid = np.zeros(SHAPE, dtype=bool)
    meta = {
        "sample_id": "example",
        "group_id": "example",
        "family": "example",
        "split": "dev",
        "porosity": 1.0,
    }
    r = metric_row(
        meta,
        0.01,
        np.zeros(SHAPE),
        ~solid,
        solid,
        {"weak_drop_floor": 1e-4},
        scalar=True,
    )
    assert r["drop_relative_abs"] is None and r["drop_error"] == pytest.approx(0.01)
    assert "full_rmse" not in r


def test_training_contract_rejects_changed_payload_and_membership(monkeypatch):
    import g6_models_evaluate as evaluate
    from g6_models_train import contract_hash

    original = {
        "data": {"train": {"example-a": "sha-a"}, "dev": {"example-b": "sha-b"}},
        "scale": 1.0,
    }
    expected = contract_hash(original)
    stored = {**original, "hash": expected}
    roles_seen = []

    def read(roles):
        roles_seen.append(roles)

    monkeypatch.setattr(evaluate, "read_split", read)
    monkeypatch.setattr(evaluate, "feature_record", lambda train, dev: original)
    evaluate.verify_training_contract(expected, stored)
    assert roles_seen == [{"train"}, {"dev"}]
    with pytest.raises(ValueError, match="digest"):
        evaluate.verify_training_contract(expected, {**stored, "scale": 2.0})
    monkeypatch.setattr(
        evaluate, "feature_record", lambda train, dev: {**original, "data": {}}
    )
    with pytest.raises(ValueError, match="membership"):
        evaluate.verify_training_contract(expected, stored)


def test_seeded_fno_arms_match_after_cold_import():
    import subprocess

    project = Path(__file__).resolve().parents[1]
    if not (project.parent / "upstream/permFNO/models/fno.py").exists():
        pytest.skip("Pinned upstream checkout is required for this architecture check")
    code = """
import sys
sys.path.insert(0, 'scripts')
import torch
from g6_models import FNO_ARMS, NeuralPressure
from g6_models_train import tensor_state_sha
hashes = set()
for arm in FNO_ARMS:
    torch.manual_seed(42)
    hashes.add(tensor_state_sha(NeuralPressure(arm)))
assert len(hashes) == 1
"""
    subprocess.run([sys.executable, "-c", code], cwd=project, check=True)
