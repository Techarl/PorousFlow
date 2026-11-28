"""Time short optimizer-step probes on Smooth; retain numerical and CUDA failures."""

import gc
import json
import sys
import time
import uuid

import torch
from decoder_trial import REV, ROOT, Sandstone, build, field_loss, revision, weights
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


def probe(data, modes, width, layers, batch, amp, lr):
    from models.fno import FNO2DEncoder

    torch.manual_seed(42)
    if width == 32:
        model = build("C", modes, layers)
    else:
        encoder = FNO2DEncoder(
            in_channels=1,
            nr_fno_layers=layers,
            fno_layer_size=width,
            fno_modes=list(modes),
            padding=8,
            coord_features=True,
            use_weight_norm=True,
        )
        model = nn.Sequential(
            encoder,
            weight_norm(nn.Conv2d(width, 4 * width, 1)),
            weight_norm(nn.Conv2d(4 * width, 1, 1)),
        )
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x, y = (torch.stack(tensors).cuda() for tensors in zip(*(data[i] for i in range(batch))))
    weight = weights(x)
    times = []
    losses = []
    for step in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            pred = model(x)
            loss = field_loss(pred.float(), y, weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        torch.nn.utils.clip_grad_value_(model.parameters(), 0.1)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        losses.append(loss.item())
    return {
        "step_seconds": times,
        "losses": losses,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main():
    upstream = ROOT.parent / "upstream"
    assert revision(upstream) == REV
    sys.path.insert(0, str(upstream / "permFNO"))
    data = Sandstone(ROOT / "data/raw/smooth_train_2D.h5")
    results = []
    folder = ROOT / "artifacts" / ("profile-" + uuid.uuid4().hex[:10])
    folder.mkdir()
    for modes, w, l, b, amp, lr in [
        ((8, 8), 16, 2, 2, False, 0.001),
        ((8, 8), 32, 2, 2, False, 0.001),
        ((16, 16), 32, 2, 2, False, 0.001),
        ((16, 16), 32, 4, 2, False, 0.001),
        ((16, 16), 32, 2, 4, False, 0.001),
        ((16, 16), 32, 2, 2, False, 0.0025),
        ((16, 16), 32, 2, 2, True, 0.001),
        ((80, 64), 32, 2, 2, False, 0.001),
        ((80, 64), 32, 2, 4, False, 0.001),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row = {"modes": modes, "width": w, "layers": l, "batch": b, "amp": amp, "lr": lr}
        try:
            row.update(probe(data, modes, w, l, b, amp, lr))
        except RuntimeError as exc:
            row["failure"] = str(exc)
        row["peak_allocated"] = torch.cuda.max_memory_allocated()
        row["peak_reserved"] = torch.cuda.max_memory_reserved()
        results.append(row)
        record = {
            "code": revision(ROOT),
            "upstream": REV,
            "seed": 42,
            "dataset": "Mendeley v2 smooth_train_2D.h5",
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "rows": results,
        }
        (folder / "result.json").write_text(json.dumps(record, indent=2))
        print(row, flush=True)


if __name__ == "__main__":
    main()
