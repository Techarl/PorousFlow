import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import s4_infer as runner
from s4_protocol import (
    SOURCE_BOUNDS,
    SOURCE_TRANSFORM,
    decode_density,
    difference,
    evaluate_row,
    field_observables,
)

ART = {"source_bounds": SOURCE_BOUNDS, "target_transform_id": SOURCE_TRANSFORM}
SMOOTH = ROOT / "data/metadata/s4_smooth.json"


def test_transform_and_tap_invariants():
    lo, hi = SOURCE_BOUNDS[-2:]
    z = np.array([-0.1, 0, 1e-6, 0.5, 1, 1.01])
    rho = decode_density(z, SOURCE_BOUNDS, SOURCE_TRANSFORM)
    assert rho[0] == rho[1] == lo and np.isclose(rho[4], hi) and rho[-1] > hi
    assert np.allclose(rho, lo + (hi - lo) * np.maximum(z, 0) ** 2, rtol=0, atol=5e-16)
    x = np.tile(np.arange(320, dtype="f8")[:, None], (1, 256))
    fill = np.zeros_like(x)
    expected = np.array([-308, -255])
    for gauge in [0, 1000, 100000]:
        res = field_observables(x + gauge, fill)
        assert np.allclose(
            [
                res["density_difference_lattice"],
                res["material_density_difference_lattice"],
            ],
            expected,
        )
    assert field_observables(x * 0 + 1, fill)["pressure_drop_lattice"] == 0
    ones = 1 - fill
    assert difference(x, ones, [0, 12], [308, 320]) == -difference(
        x, ones, [308, 320], [0, 12]
    )
    assert difference(x, ones, [0, 0], [308, 320]) is None
    fill[0:12, :] = 1
    assert field_observables(x, fill)["region_status"] == "no_fluid_support"


def test_owners_and_near_zero():
    z = np.zeros((320, 256)) + 0.3
    fill = z * 0
    pub = {
        "path": "external",
        "quantity": "encoded_density",
        "unit": "dimensionless",
        "transform_id": "publisher-sqrt-minmax-v1",
        "bounds": [0, 1, 0.5, 0.9, 1.0],
    }
    r = evaluate_row(z, fill, ART, reference=z, label_contract=pub)
    assert r["reference_below_source_min_fraction"] == 1 and "raw_encoded_rmse" not in r
    assert (
        r["pressure_drop_lattice_ae"] == 0
        and r["pressure_drop_lattice_rel_error"] is None
    )
    assert r["gauge_pressure_lattice_rmse"] > 0
    with pytest.raises(ValueError, match="extrema"):
        decode_density(z, pub["bounds"], SOURCE_TRANSFORM)
    with pytest.raises(ValueError, match="unit"):
        evaluate_row(z, fill, ART, z, {**pub, "unit": "Pa"})
    with pytest.raises(ValueError, match="metadata"):
        evaluate_row(z, fill, ART, z, None)


def test_real_release_roundtrip():
    path = ROOT / "data/raw/smooth_validation_2D.h5"
    if not path.exists():
        pytest.skip("Release not installed")
    with h5py.File(path) as f:
        y = f["output/p"][0].astype("f8")
        rho = decode_density(y, f["bounds"][:], SOURCE_TRANSFORM)
    lo, hi = SOURCE_BOUNDS[-2:]
    assert abs(np.sqrt((rho - lo) / (hi - lo)) - y).max() < 2e-6


@pytest.mark.parametrize(
    "key,bad",
    [("flow_axis", "-x"), ("axes", ["row", "channel", "y", "x"]), ("bc", "periodic")],
)
def test_contract_mismatch(tmp_path, key, bad):
    p = tmp_path / "data.json"
    data = runner.read_json(SMOOTH)
    runner.put_json(p, {**data, key: bad})
    with pytest.raises(ValueError):
        runner.read_data_manifest(p)


def test_unknown_external_cannot_score(tmp_path):
    data = runner.read_json(SMOOTH)
    data.update(geometry_origin="external", bc="unknown")
    p = tmp_path / "data.json"
    runner.put_json(p, data)
    assert runner.read_data_manifest(p)["evaluation_status"] == "unverified_physics"


@pytest.mark.parametrize("labeled", [True, False])
def test_recover_partial_and_validate_completed_results(tmp_path, monkeypatch, labeled):
    ds = runner.read_json(SMOOTH)
    src = tmp_path / "cases.h5"
    x = np.zeros((5, 1, 320, 256), dtype="f4") + 0.25
    with h5py.File(src, "w") as f:
        f["input/fill"] = x
        if labeled:
            f["output/p"] = x + 0.25
    ds.update(h5_path=str(src), sha256=runner.sha(src))
    if not labeled:
        ds.update(label=None, bc="unknown", geometry_origin="external")
    dm = tmp_path / "data.json"
    runner.put_json(dm, ds)
    a = {
        **ART,
        "artifact_id": "test",
        "weights_sha256": "test",
        "trainable_parameters": 0,
        "checkpoint_bytes": 0,
        "inference_state_bytes": 0,
        "checkpoint_epoch": 1,
    }
    am = tmp_path / "model.json"
    runner.put_json(am, a)
    monkeypatch.setattr(runner, "load_artifact", lambda *_: (torch.nn.Identity(), a))
    run = tmp_path / "out"
    original = runner.predict_fields
    calls = []

    def fail_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated stop")
        return original(*args)

    monkeypatch.setattr(runner, "predict_fields", fail_second)
    with pytest.raises(RuntimeError, match="simulated stop"):
        runner.run_export(am, dm, run, batch=2)
    assert (
        not run.exists()
        and len(list((tmp_path / "out.partial").glob("rows*.npz"))) == 1
    )
    monkeypatch.setattr(runner, "predict_fields", original)
    runner.run_export(am, dm, run, batch=2, resume=True)
    assert runner.read_json(run / "summary.json")["computed_this_invocation"] == 3
    frame = pd.read_parquet(run / "index.parquet")
    assert len(frame) == 5 and ("raw_encoded_rmse" in frame) == labeled
    if labeled:
        assert (frame.raw_encoded_rmse == 0.25).all()
    runner.run_export(am, dm, run, batch=2, resume=True)
    with pytest.raises(ValueError, match="signature"):
        runner.run_export(am, dm, run, batch=3, resume=True)
    (run / "index.csv").write_text("broken")
    with pytest.raises(ValueError, match="checksums"):
        runner.run_export(am, dm, run, batch=2, resume=True)
