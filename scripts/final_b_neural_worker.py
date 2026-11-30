"""Inference-only worker for the archived Task B torch / torchvision environment."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from dual_b_neural import network


def neural(checkpoint, images, name):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["network"] != name:
        raise ValueError("Wrong architecture in checkpoint")
    model = network(name).eval()
    model.load_state_dict(ck["model"], strict=True)
    predictions = []
    with torch.inference_mode():
        for batch in torch.from_numpy(images).split(16):
            output = model(batch[:, None].float()).flatten().numpy()
            predictions.extend(output.astype(np.float64) * ck["scale"] + ck["mean"])
    return np.array(predictions), ck


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = Path(sys.argv[1])
    archive = Path(__file__).resolve().parents[1] / "reports/dual_b_neural"
    images = np.load(folder / "images.npy", allow_pickle=False)
    if images.shape != (675, 128, 128) or images.dtype != np.bool_:
        raise ValueError("Unexpected internal mask array")
    details = {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
    }
    for name in ("small_cnn", "resnet18", "vgg19_control"):
        start = perf_counter()
        pred, ck = neural(archive / name / "best.pt", images, name)
        details[name] = {key: ck[key] for key in ("scale", "mean", "epoch")}
        details[name]["inference_s"] = perf_counter() - start
        np.save(folder / f"{name}.npy", pred, allow_pickle=False)
        print("Replayed", name, len(pred), flush=True)
    (folder / "metadata.json").write_text(json.dumps(details), encoding="utf8")


if __name__ == "__main__":
    main()
