"""Train Smooth-only controls from the reconstructed initialization of each combined FNO."""

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import h5py
import torch
from dual_a_deep_report import matches_windows_record, read_csv
from final_a_train import ROOT, digest, frozen

JOB = "final-a-matched-s42-s44"
SEEDS = (42, 43, 44)
DEST = ROOT / "reports/final_a"


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, str(arr.dtype), list(arr.shape)]).encode() + b"\n")
        h.update(arr.tobytes())
    return h.hexdigest()


def loader_hash(seed):
    state = torch.Generator().manual_seed(seed).get_state()
    return hashlib.sha256(state.numpy().tobytes()).hexdigest()


def cold_then_warm(seed):
    if "models.fno" in sys.modules:
        raise RuntimeError("This check requires a fresh interpreter")
    torch.manual_seed(seed)
    cold = frozen.make_model("fno")
    torch.manual_seed(seed)
    warm = frozen.make_model("fno")
    different = [
        k
        for k, t in cold.state_dict().items()
        if not torch.equal(t, warm.state_dict()[k])
    ]
    return {
        "seed": seed,
        "torch": str(torch.__version__),
        "upstream": frozen.REV,
        "cold_smooth_init_sha256": state_hash(cold),
        "warm_combined_init_sha256": state_hash(warm),
        "state_tensors": len(cold.state_dict()),
        "different_tensors": different,
        "loader_generator_initial_state_sha256": loader_hash(seed),
    }


def train_matched(source, expected):
    records = source / "artifacts/g7_models/gpu_jobs"
    if not any(
        m["status"] == "running" and m["stage"] == "side-g7plus-" + JOB
        for m in (json.loads(p.read_bytes()) for p in records.glob("*.json"))
    ):
        raise RuntimeError("Requires primary meter for " + JOB)
    import models.fno  # noqa: F401  Warm import before frozen.fit resets the seed.

    config = json.loads(
        (ROOT / "reports/dual_a_deep/combined/inputs.json").read_bytes()
    )
    manifest = ROOT / "reports/dual_a_cpu/manifest.csv"
    if not matches_windows_record(manifest, config["manifest_sha256"]):
        raise ValueError("Manifest differs from seed 42")
    rows = read_csv(manifest)
    train = [r for r in rows if r["split"] == "train" and r["domain"] == "smooth"]
    valid = [r for r in rows if r["group_split"] == "official_validation"]
    if (
        len(train) != 798
        or len(valid) != 157
        or {r["group"] for r in train} & {r["group"] for r in valid}
    ):
        raise ValueError("Unexpected split")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    build = frozen.make_model
    with ExitStack() as stack:
        files = {}
        for name in sorted({r["file"] for r in train + valid}):
            path = source / "data/raw" / name
            if digest(path) != config["sources"][name]:
                raise ValueError("Changed HDF5")
            files[name] = stack.enter_context(h5py.File(path))
        for seed in SEEDS:
            evidence = expected[str(seed)]
            if evidence["torch"] != str(torch.__version__) or evidence[
                "loader_generator_initial_state_sha256"
            ] != loader_hash(seed):
                raise ValueError("Generator or runtime differs from reference")
            out = ROOT / "artifacts/final_a" / JOB / str(seed)
            out.mkdir(parents=True, exist_ok=False)
            observed = {}

            def checked_build(
                kind,
                expected_hash=evidence["warm_combined_init_sha256"],
                observed=observed,
            ):
                model = build(kind)
                observed["initial_state_sha256"] = state_hash(model)
                if observed["initial_state_sha256"] != expected_hash:
                    raise ValueError(
                        "Starting weights differ from reconstructed combined run"
                    )
                return model

            frozen.SEED = seed
            with patch.object(frozen, "make_model", checked_build):
                model, stats = frozen.fit(
                    "fno",
                    frozen.Fields(train, files, False),
                    frozen.FINAL_STEPS,
                    1e-3,
                    "cuda",
                )
            scores = frozen.evaluate(model, frozen.Fields(valid, files, False), "cuda")
            path = out / "smooth_matched.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "seed": seed,
                    "kind": "fno",
                    "with_sdf": False,
                    "scale": frozen.PRESSURE_SCALE,
                },
                path,
            )
            stats.update(
                **observed,
                seed=seed,
                checkpoint_sha256=digest(path),
                parameters=sum(p.numel() for p in model.parameters()),
                loader_generator_initial_state_sha256=loader_hash(seed),
            )
            (out / "smooth_matched.json").write_text(
                json.dumps(stats, indent=2, allow_nan=False)
            )
            frozen.write_csv(out / "smooth_matched.csv", scores)
            print(seed, "smooth_matched", stats["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "repo")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "upstream")
    parser.add_argument("--make-init-audit", action="store_true")
    parser.add_argument("--inspect-seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if frozen.revision(args.upstream) != frozen.REV:
        raise ValueError("Different upstream revision")
    sys.path.insert(0, str(args.upstream / "permFNO"))
    torch.set_num_threads(1)
    if args.inspect_seed:
        print(json.dumps(cold_then_warm(args.inspect_seed)))
        return
    audit = DEST / "init_audit.json"
    if args.make_init_audit:
        result = {}
        for s in SEEDS:
            raw = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    "--inspect-seed",
                    str(s),
                    "--upstream",
                    str(args.upstream),
                ],
                text=True,
            )
            result[str(s)] = json.loads(raw)
        audit.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        return
    train_matched(args.source, json.loads(audit.read_bytes()))


if __name__ == "__main__":
    main()
