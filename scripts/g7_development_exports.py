"""Export selected native member predictions on training/development only before confirmation."""

import json
import numpy as np
import torch
from g6_models import ROOT, json_save, sha, text_sha
from g7_models import Predictor
from g7_export_models import verify
from g7_training_data import locations


def main():
    root, report, _ = locations("native")
    seal, data = verify("native")
    out = root / "development_exports"
    out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    torch.set_num_threads(3)
    with torch.inference_mode():
        for m in seal["members"]:
            ck = torch.load(
                ROOT / m["checkpoint"], map_location="cpu", weights_only=True
            )
            if ck["contract_hash"] != m["contract_hash"]:
                raise ValueError("Wrong model contract")
            net = Predictor(m["recipe"], ck["height"]).eval()
            net.load_state_dict(ck["state"])
            for role, d in data.items():
                if role not in ("train", "dev"):
                    raise ValueError("Invalid pre-confirmation population")
                p = torch.cat([net(x) * ck["scale"] for x in d.x.split(4)]).numpy()
                path = out / f"{m['recipe']}-{m['seed']}-{role}.npz"
                np.savez_compressed(
                    path,
                    pressure=p,
                    sample_id=np.array([r["sample_id"] for r in d.records]),
                )
                hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    json_save(
        report / "development_exports.json",
        {
            "selection_sha256": text_sha(report / "selection.json"),
            "export_sha256": hashes,
            "roles": ["train", "dev"],
            "inference_device": "cpu",
        },
    )
    print(len(hashes), "train/dev exports")


if __name__ == "__main__":
    main()
