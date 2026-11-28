import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT.parent/"upstream/permFNO"))
from decoder_trial import build, field_loss, lattice_density, weights


def test_reject_broadcast():
    y = torch.zeros(2,1,32,24)
    with pytest.raises(ValueError):
        field_loss(y.expand(-1,32,-1,-1),y,torch.ones_like(y))
    with pytest.raises(ValueError):
        field_loss(y,y,torch.ones_like(y[:1]))


def test_mask_and_inverse():
    fill = torch.tensor([0.,0.5,1.]).expand(2,1,18,3)
    mask = weights(fill)
    assert (mask[:,:,:12] == 1).all()
    torch.testing.assert_close(mask[0,0,12],torch.tensor([0.9,0.5,0.1]))
    bounds = [0,1,0.5,0.99,1.05]
    raw = torch.linspace(0.99,1.05,7)
    encoded = ((raw-bounds[3])/(bounds[4]-bounds[3])).sqrt()
    torch.testing.assert_close(lattice_density(encoded,bounds),raw)


def test_decoder_shapes_and_paired_start():
    x = torch.rand(2,1,24,32)
    predictions = []
    for protocol in "ABCU":
        torch.manual_seed(42)
        prediction = build(protocol)(x)
        assert prediction.shape == x.shape
        field_loss(prediction,x,weights(x)).backward()
        predictions.append(prediction.detach())
    torch.testing.assert_close(predictions[0],predictions[2],rtol=1e-5,atol=1e-6)
