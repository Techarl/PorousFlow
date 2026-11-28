import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from acquisition import select
from decoder_trial import Sandstone
from reliability import features


def test_diversity_updates_cover_distances():
    matrix = np.array([[0.0], [1.0], [5.0], [10.0]])
    got = select("diversity", 2, [0], list(range(4)), matrix, None, None, None)
    assert got == [3, 2]


def test_features_only_use_geometry():
    field = np.zeros((1, 320, 256), dtype=np.float32)
    field[:, :32] = 1
    np.testing.assert_array_equal(features(field), np.zeros(18))
    field[:, 32:-32] = 1
    np.testing.assert_array_equal(features(field), [1] * 16 + [0, 0])


def test_lazy_alignment(tmp_path):
    import h5py

    path = tmp_path / "mini.h5"
    with h5py.File(path, "w") as f:
        f["name"] = [b"one", b"two"]
        f["bounds"] = [0.0, 1.0, 0.5, 0.99, 1.05]
        f["input/fill"] = np.zeros((2, 1, 320, 256), dtype=np.float32)
        f["output/p"] = np.zeros((2, 1, 320, 256), dtype=np.float32)
        f["input/fill"][1] = 0.75
        f["output/p"][1] = 0.5
    dataset = Sandstone(path)
    assert dataset.handle is None
    x, y = dataset[1]
    assert (x == 0.75).all() and (y == 0.5).all()
    dataset.handle.close()
