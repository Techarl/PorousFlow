"""Publish a standalone pressure prediction to a new .npz file."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def save_prediction(path, arrays):
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Prediction output must end in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
            handle.close()
            os.link(temporary, path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
