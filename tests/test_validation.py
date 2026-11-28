import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from decoder_trial import build
from unet import Coordinates


def test_matched_unet_coordinates_and_scalar_output():
    fill = torch.zeros(1, 1, 64, 64)
    channels = Coordinates()(fill)
    assert torch.equal(channels[0, 1, :, 0], torch.linspace(0, 1, 64))
    assert torch.equal(channels[0, 2, 0, :], torch.linspace(0, 1, 64))
    model = build("M")
    assert sum(p.numel() for p in model.parameters()) == 42_071_665
    with torch.no_grad():
        assert model(fill).shape == fill.shape
        assert build("X")(fill).shape == fill.shape


def test_repeated_group_manifests():
    manifests = sorted((ROOT / "data/metadata").glob("smooth_group_split*.json"))
    splits = [json.loads(p.read_text()) for p in manifests]
    assert {s["seed"] for s in splits} == {4401, 4402, 4403}
    holdouts = []
    for split in splits:
        held = set(split["heldout_rows"])
        train = set(split["train_rows"])
        assert held.isdisjoint(train) and held | train == set(range(798))
        assert split["heldout_groups"] == 100
        assert all(
            held.isdisjoint(g) or set(g) <= held for g in split["multirow_groups"]
        )
        holdouts.append(frozenset(held))
    assert len(set(holdouts)) == 3
