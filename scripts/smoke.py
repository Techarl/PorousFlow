"""One FP32 step on official smooth train row 0 using the pinned upstream FNO."""
import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from torch import nn

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REV = "96d63f67c333e46840f0c3b4f1bdfff2ab9b9085"


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    assert revision(args.upstream) == REV
    sys.path.insert(0, str(args.upstream.resolve() / "permFNO"))
    from models.fno import FNOArch
    from models.feedForward import FeedForwardBlock
    from learning.loss import MaskedMSELoss

    def build():
        decoder = FeedForwardBlock(dims=2, fno_layer_size=32, num_blocks=2,
                                   factor=4, activation_fn=None, use_weight_norm=True)
        reference = FNOArch(dimension=2, nr_fno_layers=2, fno_modes=[8, 8],
                            padding=8, coord_features=True, weight_norm=True, decoder_net=decoder)
        return nn.Sequential(reference, nn.Conv2d(32, 1, 1)).cuda()

    torch.manual_seed(42)
    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_properties(0)
    assert "3070 Ti Laptop" in gpu.name
    matrix = torch.randn(2048, 2048, device="cuda")
    baseline = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved())
    product = matrix @ matrix
    torch.cuda.synchronize()
    assert product.device.index == 0 and product.shape == (2048, 2048) and product.isfinite().all()
    del matrix, product
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    path = ROOT / "data/raw/smooth_train_2D.h5"
    with h5py.File(path, "r") as f:
        x, y = (torch.from_numpy(f[key][0:1]).cuda() for key in ("input/fill", "output/p"))
        name = f["name"].asstr()[0]
        bounds = f["bounds"][:].tolist()
    assert x.shape == y.shape == (1, 1, 320, 256) and x.dtype == y.dtype == torch.float32
    mask = (1 - x) * 0.8 + 0.1
    mask[:, :, :12] = 1
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    torch.cuda.synchronize()
    start = time.perf_counter()
    pred = model(x)
    assert pred.shape == y.shape
    loss = MaskedMSELoss()(pred, y, mask)
    assert loss.isfinite()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and g.isfinite().all() for g in gradients)
    assert any(g.abs().max() > 0 for g in gradients)
    torch.nn.utils.clip_grad_value_(model.parameters(), 0.1)
    optimizer.step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    out = ROOT / "artifacts" / time.strftime("smoke-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    config = dict(seed=42, layers=2, modes=[8,8], width=32, padding=8, batch_size=1,
                  precision="float32", lr=0.001, split=path.name, row=0, name=name,
                  bounds=bounds, upstream=REV, code_commit=revision(ROOT))
    torch.save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict()), out/"step.pt")
    with torch.no_grad():
        expected = model.eval()(x)
        fresh = build().eval()
        saved = torch.load(out/"step.pt", weights_only=True)
        fresh.load_state_dict(saved["model"])
        actual = fresh(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    fields = [a.detach().cpu().numpy()[0,0] for a in (x, y, actual, (actual-y).abs())]
    np.savez_compressed(out/"fields.npz", **dict(zip(["fill","target","prediction","abs_error"], fields)))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), layout="constrained")
    lo, hi = min(fields[1].min(), fields[2].min()), max(fields[1].max(), fields[2].max())
    for ax, field, title in zip(axes, fields, ["Fill","Target","After one step","Absolute error"]):
        scale = dict(vmin=lo, vmax=hi) if title in ("Target","After one step") else {}
        im = ax.imshow(field.T, origin="lower", **scale)
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=0.65)
    fig.savefig(out/"fields.png", dpi=140)
    result = dict(config=config, torch=str(torch.__version__), runtime=torch.version.cuda,
                  sqlite=sqlite3.sqlite_version, gpu=gpu.name, total_bytes=gpu.total_memory,
                  matrix_device="cuda:0", matrix_shape=[2048,2048], matrix_baseline_bytes=baseline,
                  step_seconds=seconds, peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                  parameters=sum(p.numel() for p in model.parameters()), masked_mse_before_step=loss.item(),
                  reload_max_difference=(expected-actual).abs().max().item(), checkpoint_bytes=(out/"step.pt").stat().st_size,
                  artifact_dir=str(out.relative_to(ROOT)), tensors=list(x.shape))
    report = json.dumps(result, indent=2)
    (out/"result.json").write_text(report+"\n",encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
