"""Predict the native fixture pressure, tap drop and resistance from a binary XY geometry."""

import argparse
import hashlib
import io
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_propagation

from g7_models import RECIPES, infer
from g7_native_data import FIX, ROOT, digest, document, selected_split
from g7_scoring import port_active


def pressure_from_geometry(core, selection, recipe, seeds, device):
    if core.dtype != np.bool_ or core.shape != (FIX.height, FIX.height):
        raise ValueError(
            "The input must be a 128 x 128 boolean raster in x,y order, True for solid"
        )
    solid = np.pad(core, ((FIX.core_bounds[0], FIX.core_bounds[0]), (0, 0)))
    seed = np.zeros_like(solid)
    seed[0] = True
    if not binary_propagation(seed, mask=~solid)[-1].any():
        raise ValueError("No face-connected inlet-to-outlet path under this fixture")
    members = []
    for seed_id in seeds:
        matches = [
            m
            for m in selection["members"]
            if m["seed"] == seed_id and m["recipe"] == recipe
        ]
        if len(matches) != 1:
            raise ValueError("Requested recipe or seed is absent from the selection")
        member = matches[0]
        path = ROOT / member["checkpoint"]
        if digest(path) != member["weights_sha256"]:
            raise ValueError(f"Model weight mismatch at {path}")
        field = infer(path, [solid], device=device)[0]
        if field.shape != solid.shape or not np.isfinite(field).all():
            raise ValueError("Invalid pressure prediction")
        members.append(field)
    fields = np.asarray(members)
    mean_field = fields.mean(axis=0, dtype="f8")
    drops = np.array([FIX.drop(field) for field in fields])
    return dict(
        pressure=mean_field,
        member_pressure=fields,
        active=port_active(solid, False),
        solid=solid,
        member_drop=drops,
        seeds=np.asarray(seeds),
        drop=FIX.drop(mean_field),
        resistance=FIX.drop(mean_field) / FIX.imposed_flux,
        imposed_flux=FIX.imposed_flux,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--id", help="Registered native geometry ID")
    source.add_argument("--mask", type=Path, help="128 x 128 boolean .npy in x,y order")
    cli.add_argument("--recipe", choices=RECIPES, default="fill_drop")
    cli.add_argument(
        "--seed", type=int, choices=(42, 43, 44), help="Default is all three seeds"
    )
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    selection_path = ROOT / "reports/g7_models/native/selection.json"
    seal = document(selection_path)
    if seal["domain"] != "native" or seal["heldout_labels_opened"] != 0:
        raise ValueError("Invalid native selection seal")
    split = selected_split(seal, "data/metadata/g7_split.json")
    path = args.mask
    if args.id:
        rows = [row for row in document(split)["rows"] if row["sample_id"] == args.id]
        if len(rows) != 1:
            raise ValueError("Unknown native geometry ID")
        path = ROOT / rows[0]["mask_path"]
    mask_bytes = path.read_bytes()
    mask_hash = hashlib.sha256(mask_bytes).hexdigest()
    if args.id and mask_hash != rows[0]["mask_sha256"]:
        raise ValueError("Changed native geometry")
    if args.output.suffix.lower() != ".npz":
        raise ValueError("Output filename must end in .npz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed] if args.seed else [42, 43, 44]
    fields = pressure_from_geometry(
        np.load(io.BytesIO(mask_bytes), allow_pickle=False),
        seal,
        args.recipe,
        seeds,
        args.device,
    )
    hashes = {
        m["seed"]: m["weights_sha256"]
        for m in seal["members"]
        if m["recipe"] == args.recipe
    }
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(
                f,
                **fields,
                selection_sha256=digest(selection_path, text=True),
                weights_sha256=np.array([hashes[seed] for seed in seeds]),
                geometry_sha256=mask_hash,
                recipe=args.recipe,
            )
            f.close()
            os.link(tmp, args.output)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)
    print(
        json.dumps(
            dict(
                output=str(args.output),
                recipe=args.recipe,
                seeds=seeds,
                drop=fields["drop"],
                resistance=fields["resistance"],
                imposed_flux=FIX.imposed_flux,
                units="common numerical fixture units per unit depth",
                pressure_gauge="mean downstream tap is zero",
                device=args.device,
            )
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
