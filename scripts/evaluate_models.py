"""Evaluate final Smooth checkpoints on a common device, field grid and metric space."""

import argparse
import io
import json
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch
from decoder_trial import REV, ROOT, Sandstone, build, check_fields, revision, weights
from torch import nn
from torch.nn.functional import avg_pool2d
from torch.utils.data import DataLoader


class POD(nn.Module):
    def __init__(self, state):
        super().__init__()
        k = len(state["coeff_scale"])
        self.net = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, k))
        self.net.load_state_dict(state["model"])
        for key in ("basis", "mean", "coeff_scale", "xmean", "xscale"):
            self.register_buffer(key, state[key])

    def forward(self, x):
        features = (avg_pool2d(x, 16).flatten(1) - self.xmean) / self.xscale
        y = (self.net(features) * self.coeff_scale) @ self.basis + self.mean
        return y.reshape(len(x), 1, 320, 256)


def load_predictor(spec, checkpoint_name="latest"):
    folder, key = spec.split("/")
    run = ROOT / "artifacts" / folder
    if key == "POD":
        model = POD(torch.load(run / "pod_mlp.pt", map_location="cpu", weights_only=True))
    else:
        config = json.loads((run / "config.json").read_text())
        model = build(key.split("-")[0], config["modes"], config["layers"])
        saved = torch.load(run / key / f"{checkpoint_name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        del saved
    return model.eval()


@torch.inference_mode()
def compare(spec, data, out):
    folder, key = spec.split("/")
    model = load_predictor(spec)
    payload = io.BytesIO()
    torch.save(model.state_dict(), payload)
    model.cuda().eval()
    sample = data[0][0][None].cuda()
    for _ in range(10):
        model(sample)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(100):
        model(sample)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 10
    records = []
    reference_field_sum = 0.0
    for x, y in DataLoader(data, batch_size=4):
        x, y = x.cuda(), y.cuda()
        pred = model(x)
        mask = weights(x)
        check_fields(pred, y, mask)
        err = pred - y
        # Upstream evaluation reverses only the square-root transform.
        reverse = pred.clamp_min(0).square()
        ref = y.clamp_min(0).square()
        reference_field_sum += (
            len(y) * ((reverse - ref).square() * mask).sum().item() / mask.sum().item()
        )
        pin = reverse[:, :, :12].mean(dim=(1, 2, 3))
        tin = ref[:, :, :12].mean(dim=(1, 2, 3))
        for j in range(len(y)):
            row = len(records)
            records.append(
                {
                    "row": row,
                    "name": data.handle["name"].asstr()[row],
                    "mae": err[j].abs().mean().item(),
                    "mse": err[j].square().mean().item(),
                    "relative_l2": (err[j].norm() / y[j].norm()).item(),
                    "inlet_prediction": pin[j].item(),
                    "inlet_target": tin[j].item(),
                    "outside_fraction": ((pred[j] < 0) | (pred[j] > 1)).float().mean().item(),
                    "squared_error_weighted": ((reverse[j] - ref[j]).square() * mask[j]).sum().item(),
                    "weight": mask[j].sum().item(),
                    "minimum": pred[j].min().item(),
                    "maximum": pred[j].max().item(),
                }
            )
    table = pd.DataFrame(records)
    table.to_parquet(out / (folder + "-" + key + ".parquet"), index=False)
    error = table.inlet_prediction - table.inlet_target
    return {
        "artifact_dir": folder,
        "member": key,
        "mae": table.mae.mean(),
        "rmse": np.sqrt(table.mse.mean()),
        "rel_l2": table.relative_l2.mean(),
        "output_min": table.minimum.min(),
        "output_max": table.maximum.max(),
        "outside_fraction": table.outside_fraction.mean(),
        "inlet_mae": error.abs().mean(),
        "inlet_mape_percent": 100 * (error / (table.inlet_target + 1e-8)).abs().mean(),
        "inlet_max_ae": error.abs().max(),
        "worst_relative_l2": float(table.relative_l2.max()),
        "worst_name": table.loc[table.relative_l2.idxmax(), "name"],
        "inlet_r2": 1
        - error.pow(2).sum() / (table.inlet_target - table.inlet_target.mean()).pow(2).sum(),
        "inverse_power_weighted_mse": table.squared_error_weighted.sum() / table.weight.sum(),
        "reference_batch_weighted_field_mse": reference_field_sum / len(data),
        "cuda_inference_ms": ms,
        "inference_state_bytes": payload.tell(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    assert revision(ROOT.parent / "upstream") == REV
    sys.path.insert(0, str(ROOT.parent / "upstream/permFNO"))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = Sandstone(ROOT / "data/raw/smooth_validation_2D.h5")
    out = ROOT / "artifacts" / ("evaluation-" + uuid.uuid4().hex[:10])
    out.mkdir()
    results = [compare(s, data, out) for s in args.models]
    (out / "result.json").write_text(
        json.dumps(
            {
                "code": revision(ROOT),
                "results": results,
                "gpu": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
            },
            indent=2,
        )
    )
    print(out, flush=True)
