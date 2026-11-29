"""Freeze authenticated manifests for completed official FNO checkpoints."""

import argparse
import hashlib
import io
import json

import torch
from inference import model_for
from smoke import REV, ROOT

REGISTRY = ROOT / "data/metadata/s4_models"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def register(run, key, seed):
    folder = ROOT / "artifacts" / run
    cfg = read(folder / "config.json")
    historical = read(ROOT / "artifacts/decoder-b3f03600e6/config.json")
    settings = {k: v for k, v in cfg.items() if k not in {"code", "modes", "seeds"}}
    if settings != {k: historical[k] for k in settings} or cfg["modes"] != (
        [8, 8] if key == "compact" else [80, 64]
    ):
        raise ValueError("Training protocol differs from the fixed Smooth comparison")
    member = f"{run}/C-{seed}"
    weights = ROOT / "artifacts" / member / "latest.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    assert (
        state["config"] == cfg
        and state["history"][-1]["epoch"] == 50
        and state["seed"] == seed
    )
    del state
    model = model_for(member, "latest", "cpu")
    params = sum(p.numel() for p in model.parameters())
    with io.BytesIO() as buf:
        torch.save(model.state_dict(), buf)
        state_bytes = buf.tell()
    file_id = f"{key}-{seed}"
    publisher = read(ROOT / "data/metadata/mendeley-v2.json")
    train = next(v for v in publisher if v["filename"] == cfg["train"])
    filename = f"data/metadata/s4_models/{file_id}.json"
    result = {
        "artifact_id": file_id,
        "member": member,
        "checkpoint": "latest",
        "weights_path": weights.relative_to(ROOT).as_posix(),
        "weights_sha256": digest(weights),
        "checkpoint_bytes": weights.stat().st_size,
        "inference_state_bytes": state_bytes,
        "trainable_parameters": params,
        "architecture": "FNO-C",
        "full_model_config": {
            "dimension": 2,
            "modes": cfg["modes"],
            "layers": 2,
            "width": 32,
            "padding": 8,
            "coord_features": True,
            "weight_norm": True,
            "decoder": [32, 128, 1],
            "protocol": "C",
        },
        "source_code_commit": cfg["code"],
        "upstream_commit": REV,
        "training_seed": seed,
        "checkpoint_epoch": 50,
        "checkpoint_selection_rule": "fixed final epoch",
        "training_data_manifest": "data/metadata/mendeley-v2.json",
        "train_sha256": train["sha256"],
        "split_hash": hashlib.sha256(
            json.dumps(cfg["train_rows"], separators=(",", ":")).encode()
        ).hexdigest(),
        "full_training_config": cfg,
        "target_quantity": "encoded lattice density",
        "target_transform_id": "smooth-v2-sqrt-density",
        "source_bounds": cfg["bounds"],
        "input_contract": {
            "axes": ["row", "channel", "x", "y"],
            "shape": [None, 1, 320, 256],
            "fill": "solid_fraction",
            "flow": "+x",
        },
        "output_contract": {
            "shape": [None, 1, 320, 256],
            "quantity": "encoded_lattice_density",
            "dtype": "float32",
        },
        "known_evaluation_refs": [
            f"reports/runs/{run}.json",
            "reports/sprint4_summary.md",
        ],
        "restore": f"Restore {weights.relative_to(ROOT).as_posix()} and artifacts/{run}/config.json; git -C ../upstream checkout {REV}",
        "inference_command": f"python scripts/s4_infer.py --model {filename} --data data/metadata/s4_smooth.json --device cpu --output artifacts/s4_exports/{file_id}-smooth",
    }
    REGISTRY.mkdir(parents=True, exist_ok=True)
    target = REGISTRY / (file_id + ".json")
    if target.exists():
        if read(target) != result:
            raise ValueError(f"Conflicting manifest: {target}")
    else:
        with target.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
    return file_id


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compact-repeat", help="Completed 43/44 run ID")
    args = p.parse_args()
    for family, run, seeds in [
        ("standard", "decoder-6e6e0825cc", [42]),
        ("standard", "decoder-7ed829e334", [43, 44]),
        ("compact", "decoder-b3f03600e6", [42]),
        ("compact", args.compact_repeat, [43, 44]),
    ]:
        if run:
            for s in seeds:
                print(register(run, family, s), flush=True)
