"""Grouped Adam image regression worker for the shared GPU scheduler."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]


def network(name):
    if name == "small_cnn":
        layers = []
        for cin, cout in [(1, 16), (16, 32), (32, 64)]:
            layers.extend([nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        return nn.Sequential(*layers, nn.AvgPool2d(8), nn.Flatten(), nn.Linear(256, 1))
    if name == "resnet18":
        from torchvision.models import resnet18
        model = resnet18(weights=None, num_classes=1)
        model.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        model.avgpool = nn.AvgPool2d(4)
        return model
    # VGG19 convolutional configuration with a reduced regression head.
    # This model is an architecture control; the publisher used a tuned Keras model.
    from torchvision.models.vgg import cfgs, make_layers
    features = make_layers(cfgs["E"])
    features[0] = nn.Conv2d(1, 64, 3, padding=1)
    return nn.Sequential(features, nn.AvgPool2d(4), nn.Flatten(),
                         nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 64),
                         nn.ReLU(), nn.Linear(64, 1))


def load_data():
    with (ROOT / "data/metadata/dual_b_rows.tsv").open(encoding="utf8", newline="") as f:
        audit = {r["sample_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    with (ROOT / "reports/dual_b_models/split_features.csv").open(encoding="utf8", newline="") as f:
        split = list(csv.DictReader(f))
    images, labels, rows = [], [], []
    for r in split:
        a = audit[r["sample_id"]]
        if r["split"] == "external_overlap_excluded":
            continue
        if r["tier"] != a["tier"] or (r["split"] in {"train", "dev", "internal"}) != (a["role"] == "synthetic"):
            raise ValueError("Split disagrees with audit")
        if r["eligible"] != "True":
            if (r["split"] in {"external", "external_dev"} and r["tier"] == "3"
                    and a["reason"] == "documented_continuity_tolerance_failed"):
                r["split"] += "_failed_continuity"
            else:
                continue
        raw = (ROOT / a["geometry_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != a["geometry_sha256"]:
            raise ValueError(r["sample_id"])
        with Image.open(io.BytesIO(raw)) as im:
            images.append(np.rot90(np.array(im.convert("L")) >= 150, -1))
        labels.append(float(a["published_k"]))
        rows.append(r)
    return torch.tensor(np.stack(images), dtype=torch.uint8)[:, None], np.array(labels), rows


def train(name, epochs, cohort):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    images, labels, rows = load_data()
    idx = {s: [i for i, r in enumerate(rows) if r["split"] == s and
               (cohort == "published_sensitivity" or r["tier"] == "1")]
           for s in ["train", "dev", "internal", "external", "external_dev",
                     "external_failed_continuity", "external_dev_failed_continuity"]}
    if not idx["train"] or not idx["dev"]:
        raise ValueError(f"Insufficient qualified train/dev rows for {cohort}")
    tr = idx["train"]
    mean, scale = labels[tr].mean(), labels[tr].std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Undefined training scale")
    target = torch.tensor((labels-mean)/scale, dtype=torch.float)
    dataset = TensorDataset(images[tr], target[tr])
    batches = DataLoader(dataset, batch_size=16, shuffle=True,
                         generator=torch.Generator().manual_seed(42))
    model = network(name).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    out = ROOT / "artifacts/dual_b_neural" / cohort / name
    out.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def predict(indices):
        model.eval()
        return np.concatenate([model(images[indices[k:k+16]].float().cuda()).flatten().cpu().numpy()
                               for k in range(0, len(indices), 16)]) * scale + mean

    best = float("inf")
    history = []
    start = perf_counter()
    for epoch in range(epochs):
        model.train()
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.mse_loss(model(x.float().cuda()).flatten(), y.cuda()).backward()
            optimizer.step()
        dev_mae = float(np.abs(predict(idx["dev"]) - labels[idx["dev"]]).mean())
        history.append(dev_mae)
        if dev_mae < best:
            best = dev_mae
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, mean=float(mean),
                            scale=float(scale), network=name), out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
    fit_s = perf_counter()-start
    model.load_state_dict(torch.load(out/"best.pt", weights_only=True)["model"])
    start = perf_counter()
    with (out/"predictions.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id","split","folder","family","tier","published_k","predicted_k"])
        for s, indices in idx.items():
            if s != "train" and indices:
                for i, pred in zip(indices, predict(indices)):
                    r = rows[i]
                    writer.writerow([r["sample_id"],s,r["folder"],r["family"],r["tier"], labels[i],pred])
    (out/"run.json").write_text(json.dumps(dict(train_seconds=fit_s,
        inference_and_export_s=perf_counter()-start, parameter_count=sum(p.numel() for p in model.parameters()),
        counts={s:len(ii) for s,ii in idx.items()}, dev_mae_by_epoch=history,
        seed=42, batch_size=16, target="train-standardized raw published K",
        additional_download_bytes=0), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["small_cnn","resnet18","vgg19_control"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--cohort", choices=["verified","published_sensitivity"], required=True)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    train(args.model, args.epochs, args.cohort)
