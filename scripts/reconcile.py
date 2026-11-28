"""Replay archived predictions through the released loss, holding checkpoint and rows fixed."""
import json
import sys
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader
from decoder_trial import ROOT, REV, Sandstone, revision, weights
from evaluate_models import load_predictor


@torch.inference_mode()
def measure(checkpoint):
    from learning.loss import MaskedMSELoss
    model = load_predictor("decoder-6e6e0825cc/C-42", checkpoint).cuda()
    data = Sandstone(ROOT/"data/raw/smooth_validation_2D.h5")
    records = {}
    inlet = []
    for x, y in DataLoader(data, batch_size=4):
        x, y = x.cuda(), y.cuda()
        p = model(x)
        w = weights(x)
        for space, a, b in [("encoded",p,y),("inverse_power",p.clamp_min(0).square(),y.square())]:
            if space=="inverse_power":
                inlet.extend(torch.stack([t[:,:,:12].mean((1,2,3)) for t in (a,b)],dim=1).tolist())
            err = (a-b).square()
            mass = w.flatten(1).sum(1)
            num = (w*err).flatten(1).sum(1)
            scores = dict(unweighted=err.mean(), per_sample=(num/mass).mean(),
                          batch_weighted=MaskedMSELoss()(a,b,w),
                          broadcast32=MaskedMSELoss()(a.expand(-1,32,-1,-1),b,w),
                          weighted_num=num.sum(), mass=mass.sum())
            for k,v in scores.items():
                records.setdefault((space,k),[]).append(v.item())
    out = {}
    for space in ("encoded","inverse_power"):
        out[space] = {k:float(np.mean(records[space,k])) for k in ("unweighted","per_sample","batch_weighted","broadcast32")}
        out[space]["global_weighted"] = sum(records[space,"weighted_num"])/sum(records[space,"mass"])
        assert np.isclose(out[space]["broadcast32"],32*out[space]["batch_weighted"],rtol=1e-5)
    a,b = np.asarray(inlet).T
    out["inlet"] = dict(mae=float(np.mean(abs(a-b))),r2=float(1-((a-b)**2).sum()/((b-b.mean())**2).sum()))
    return out


if __name__=="__main__":
    assert revision(ROOT.parent/"upstream")==REV
    sys.path.insert(0,str(ROOT.parent/"upstream/permFNO"))
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    out=ROOT/"artifacts"/("reconcile-"+uuid.uuid4().hex[:10])
    out.mkdir()
    result=dict(code=revision(ROOT),upstream=REV,run="decoder-6e6e0825cc/C-42",batch=4,rows=100,
                best=measure("best"),final=measure("latest"))
    (out/"result.json").write_text(json.dumps(result,indent=2))
    print(out,flush=True)
