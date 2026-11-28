import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import inference
from streamlit.testing.v1 import AppTest
from validate_physical import diagnostics, pressure_lu


def test_pressure_and_fluid_edge_support():
    bounds = [0, 1, 0.5, 1, 4]
    assert np.allclose(pressure_lu(np.array([-1, 0, 0.5, 1]), bounds), [0, 0, 0.25, 1])
    t = np.tile(np.linspace(1, 0.5, 320)[:, None], (1, 256))
    fill = np.zeros_like(t)
    fill[100:105, 20:30] = 1
    p = t.copy()
    p[fill == 1] = 1
    r = diagnostics(p, t, fill, bounds)
    assert r["gradient_x_rmse"] == r["gradient_y_rmse"] == r["drop_ae"] == 0
    assert r["inverse_drop_rel_error"] == 0
    assert (
        diagnostics(np.ones_like(t), t, fill, bounds)["inverse_drop_rel_error"] is None
    )


@pytest.mark.parametrize("labeled", [False, True])
def test_batch_export_and_incomplete_run(tmp_path, monkeypatch, labeled):
    model = torch.nn.Identity()
    monkeypatch.setattr(inference, "model_for", lambda *args: model)
    source = tmp_path / "sample.h5"
    monkeypatch.setattr(inference, "checkpoint_path", lambda *args: source)
    with h5py.File(source, "w") as f:
        x = np.zeros((3, 1, 320, 256), np.float32)
        f["input/fill"] = x
        if labeled:
            f["output/p"] = x + 1
    root = tmp_path / "outputs"
    out = inference.export_batch(
        source, "run/C-42", device="cpu", batch=2, output_root=root
    )
    with h5py.File(out / "predictions.h5") as f:
        assert np.array_equal(f["prediction"][:], x)
    rows = pd.read_parquet(out / "index.parquet")
    assert rows.row.tolist() == [0, 1, 2]
    if labeled:
        assert (rows.encoded_rmse == 1).all()
    else:
        assert "encoded_rmse" not in rows
    with h5py.File(source, "r+") as f:
        f["input/fill"][2, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Fill"):
        inference.export_batch(source, "run/C-42", batch=2, output_root=root)
    assert list(root.iterdir()) == [out]


def test_research_lab_and_batch_navigation():
    app = AppTest.from_file(
        str(ROOT / "scripts/workbench.py"), default_timeout=30
    ).run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 4
    app.sidebar.radio[0].set_value("Batch inference").run()
    assert app.button[0].label == "Run batch" and not app.exception
