"""Geometry-only pressure inference and matched pressure losses on geometrically similar fixtures."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from g6_models import NeuralPressure, masked_mse_per_row

RECIPES = {
    "fill_full": ("fill", "full"),
    "fill_core": ("fill", "core"),
    "fill_drop": ("fill", "drop"),
    "sdf_drop": ("sdf", "drop"),
    "fill_mixed": ("fill", "mixed"),
    "cnn_drop": ("cnn", "drop"),
}


@dataclass(frozen=True)
class Fixture:
    height: int

    def __post_init__(self):
        if self.height < 32 or self.height % 32:
            raise ValueError(
                "Fixture requires 32k equally spaced transverse cell centers"
            )

    @property
    def width(self):
        return 5 * self.height // 4

    @property
    def core(self):
        return slice(self.height // 8, 9 * self.height // 8)

    @property
    def upstream(self):
        return slice(self.height // 32, 3 * self.height // 32)

    @property
    def downstream(self):
        return slice(37 * self.height // 32, 39 * self.height // 32)

    def drop(self, p):
        return p[..., self.upstream, :].mean((-2, -1)) - p[
            ..., self.downstream, :
        ].mean((-2, -1))

    def features(self, solid):
        if solid.dtype != bool or solid.shape != (self.width, self.height):
            raise ValueError("Expected a buffered x/y boolean native raster")
        if solid[: self.core.start].any() or solid[self.core.stop :].any():
            raise ValueError("Buffers must be open")
        walls = np.pad(solid, ((0, 0), (1, 1)), constant_values=True)
        d = distance_transform_edt(~walls) - distance_transform_edt(walls)
        return torch.from_numpy(
            np.stack([solid, d[:, 1:-1] / self.height]).astype("f4")
        )


class Predictor(nn.Module):
    def __init__(self, recipe, height):
        super().__init__()
        kind, _ = RECIPES[recipe]
        self.sdf = kind == "sdf"
        self.fix = Fixture(height)
        self.network = NeuralPressure(
            "cnn" if kind == "cnn" else "fno_fill_base"
        ).network

    def forward(self, features):
        if not self.sdf:
            features = torch.cat(
                [features[:, :1], torch.zeros_like(features[:, 1:2])], dim=1
            )
        p = self.network(features)[:, 0]
        return p - p[:, self.fix.downstream].mean((-2, -1), keepdim=True)


def components(fix, pred, truth, active):
    e = pred - truth
    core = fix.core
    field = masked_mse_per_row(e[:, core], active[:, core])
    drop_err = fix.drop(e)
    return field, drop_err


def loss_for(recipe, fix, pred, truth, active, scales):
    typ = RECIPES[recipe][1]
    if typ == "full":
        return (pred - truth).square().mean()
    f, e = components(fix, pred, truth, active)
    if typ == "core":
        return f.mean()
    per_geometry = f + e.square()
    if typ == "mixed":
        amp = fix.drop(truth).abs().clamp_min(scales["mix_floor"])
        return (
            0.5 * per_geometry * (1 + (scales["drop_median"] / amp).square())
        ).mean()
    return per_geometry.mean()


def stratified_metrics(fix, pred, truth, active, scales):
    fields, error = components(fix, pred, truth, active)
    field = fields.sqrt()
    amp = fix.drop(truth).abs()
    rms = masked_mse_per_row(truth[:, fix.core], active[:, fix.core]).sqrt()
    field_rel = field / rms.clamp_min(scales["eval_floor"])
    drop_rel = error.abs() / amp.clamp_min(scales["eval_floor"])
    bin_id = torch.bucketize(amp, truth.new_tensor(scales["tertiles"]))
    per_bin = []
    for i in range(3):
        mask = bin_id == i
        count = int(mask.sum())
        if count:
            per_bin.append(
                {
                    "bin": i,
                    "n": count,
                    "core_rel": float(field_rel[mask].mean()),
                    "drop_rel": float(drop_rel[mask].mean()),
                    "core_rmse": float(field[mask].mean()) * scales["scale"],
                    "drop_mae": float(error[mask].abs().mean()) * scales["scale"],
                }
            )
    return {
        "absolute": float((field + error.abs()).mean()) * scales["scale"],
        "balanced": float(np.mean([r["core_rel"] + r["drop_rel"] for r in per_bin])),
        "core_rmse": float(field.mean()) * scales["scale"],
        "drop_mae": float(error.abs().mean()) * scales["scale"],
        "core_relative": float(field_rel.mean()),
        "drop_relative": float(drop_rel.mean()),
        "negative_drop_rate": float((fix.drop(pred) < 0).float().mean()),
        "bins": per_bin,
    }


def infer(checkpoint, solids, device="cpu", batch=8):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Predictor(data["recipe"], data["height"]).to(device)
    model.load_state_dict(data["state"])
    model.eval()
    features = torch.stack([model.fix.features(s) for s in solids])
    with torch.inference_mode():
        return torch.cat(
            [(model(x.to(device)) * data["scale"]).cpu() for x in features.split(batch)]
        ).numpy()
