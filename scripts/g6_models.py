"""Pressure predictors and readouts for the fixed discrete velocity-driven benchmark."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt
from torch import nn
from torch.nn import functional as F
from unet import Coordinates, UNet

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/metadata/g6_model_protocol.json"
CFG = json.loads(PROTOCOL.read_bytes())
SPLIT = ROOT / "data/metadata/g6_split.json"
LABELS = ROOT / "artifacts/g6_reference/labels"
RUNS = ROOT / "artifacts/g6_models"
REPORT = ROOT / "reports/g6_models"
FNO_ARMS = [
    f"fno_{feature}_{loss}"
    for feature in ("fill", "sdf")
    for loss in ("base", "engineering")
]
SHAPE = tuple(CFG["shape_xy"])
A, B = CFG["core_x"]
UP, DOWN = (slice(*s) for s in CFG["taps_x"])


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def text_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def json_save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def feature_tensor(solid):
    """Canonical features for one entire geometry; pressure is never read here."""
    solid = np.asarray(solid, dtype=bool)
    if solid.shape != SHAPE or np.any(solid[:A]) or np.any(solid[B:]):
        raise ValueError("Expect a frozen 40 x 32 mask with two open buffers")
    padded = np.pad(solid, ((0, 0), (1, 1)), constant_values=True)
    sdf = (distance_transform_edt(~padded) - distance_transform_edt(padded))[:, 1:-1]
    return torch.from_numpy(np.stack((solid, sdf / SHAPE[1])).astype("float32"))


def near_wall(solid):
    padded = np.pad(solid, ((0, 0), (1, 1)), constant_values=True)
    adj = binary_dilation(padded)[:, 1:-1] & ~solid
    adj[:A] = False
    adj[B:] = False
    return adj


def outlet_gauge(p):
    return p - p[..., DOWN, :].mean((-2, -1), keepdim=True)


def tap_drop(p):
    return p[..., UP, :].mean((-2, -1)) - p[..., DOWN, :].mean((-2, -1))


def dense_features(x):
    core = x[:, :, A:B]
    pooled = F.avg_pool2d(core, 4).flatten(1)
    return torch.cat(
        [pooled, core.mean(-1).flatten(1), core.mean(-2).flatten(1)], dim=1
    )


class Regression(nn.Module):
    def __init__(self, state):
        super().__init__()
        for key, value in state.items():
            self.register_buffer(key, value)

    def forward(self, x):
        z = (dense_features(x) - self.xmean) / self.xstd
        coeff = z @ self.weight + self.bias
        if hasattr(self, "basis"):
            return outlet_gauge((coeff @ self.basis + self.center).reshape(-1, *SHAPE))
        return coeff.flatten()


class NeuralPressure(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.sdf = "sdf" in arm
        if arm == "cnn":
            self.network = nn.Sequential(Coordinates(), UNet(inputs=4))
        else:
            upstream = ROOT.parent / "upstream"
            expected = "96d63f67c333e46840f0c3b4f1bdfff2ab9b9085"
            if (
                subprocess.check_output(
                    ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
                ).strip()
                != expected
            ):
                raise ValueError(
                    "Expected the registered Permeability-from-FNO checkout"
                )
            sys.path.insert(0, str(upstream / "permFNO"))
            # Upstream defines a randomly initialized default decoder during its first import.
            with torch.random.fork_rng(devices=[]):
                from models.fno import FNO2DEncoder

            c = CFG["fno"]
            encoder = FNO2DEncoder(
                in_channels=2,
                nr_fno_layers=c["layers"],
                fno_layer_size=c["width"],
                fno_modes=c["modes"],
                padding=c["padding"],
                coord_features=True,
            )
            self.network = nn.Sequential(
                encoder, nn.Conv2d(c["width"], 48, 1), nn.GELU(), nn.Conv2d(48, 1, 1)
            )

    def forward(self, features):
        x = (
            features
            if self.sdf
            else torch.cat([features[:, :1], torch.zeros_like(features[:, 1:2])], dim=1)
        )
        return outlet_gauge(self.network(x)[:, 0])


def load_predictor(path, device="cpu"):
    row = torch.load(path, map_location="cpu", weights_only=True)
    if row["protocol"] != text_sha(PROTOCOL):
        raise ValueError("Model and registered protocol differ")
    if row["model"] in ("low_rank", "scalar"):
        model = Regression(row["state"])
    else:
        model = NeuralPressure(row["model"])
        model.load_state_dict(row["state"])
    return model.to(device).eval(), row["scale"]


def predict_masks(path, solids, device="cpu"):
    """Physical lattice-pressure fields or scalar lattice drops from geometry only."""
    model, scale = load_predictor(path, device)
    with torch.inference_mode():
        features = torch.stack([feature_tensor(s) for s in solids]).to(device)
        return (model(features) * scale).cpu().numpy()


def masked_mse_per_row(diff, mask):
    return (diff.square() * mask).sum((-1, -2)) / mask.sum((-1, -2)).clamp_min(1)


def loss_function(pred, truth, active, engineering):
    diff = pred - truth
    if engineering:
        return (
            masked_mse_per_row(diff[:, A:B], active[:, A:B]) + tap_drop(diff).square()
        ).mean()
    return diff.square().mean()


def validation_score(pred, truth, active):
    err = pred - truth
    return (
        masked_mse_per_row(err[:, A:B], active[:, A:B]).sqrt() + tap_drop(err).abs()
    ).mean()


def fit_regression(model, x, target, active):
    x = dense_features(x.cpu()).double()
    target, active = target.cpu().double(), active.cpu()
    state = {"xmean": x.mean(0), "xstd": x.std(0, unbiased=False).clamp_min(1e-4)}
    x = (x - state["xmean"]) / state["xstd"]
    if model == "scalar":
        y = tap_drop(target)[:, None]
    else:
        count = active.sum(0).clamp_min(1)
        center = (target * active).sum(0) / count
        residuals = ((target - center) * active).flatten(1)
        _, _, vt = torch.linalg.svd(residuals, full_matrices=False)
        basis = vt[: min(8, len(x) - 1)]
        state.update(center=center.flatten(), basis=basis)
        y = residuals @ basis.T
    state["bias"] = y.mean(0)
    state["weight"] = torch.linalg.solve(
        x.T @ x + 10 * torch.eye(x.shape[1], dtype=x.dtype), x.T @ (y - state["bias"])
    )
    return {k: v.float().contiguous() for k, v in state.items()}
