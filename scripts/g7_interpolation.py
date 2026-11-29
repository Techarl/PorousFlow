"""Train-only eight-geometry interpolation diagnostic at fixed G7 terminal update."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from g6_models import ROOT, json_save, sha, text_sha
from g6_models_train import atomic_weights, tensor_state_sha, torch_setup
from g7_gpu import JOBS, gpu_job
from g7_models import Fixture, Predictor, loss_for
from g7_training_data import compact, read, train_scales

REPORT = ROOT / "reports/g7_models/interpolation"
REG = REPORT / "protocol.json"
RELEASE = ROOT / "data/releases/g7/interpolation"
STAGE = "supplement-eight-interpolation"
BASE = ROOT / "reports/g7_models/native/selection.json"
SEED, STEPS, LIMIT = 42, 3200, 1260
RECIPES = ("fill_drop", "fill_mixed")
FIX = Fixture(128)


def doc(p):
    return json.loads(p.read_bytes())


def population():
    seal = doc(BASE)
    source = ROOT / seal["split_path"]
    tr = read("native", {"train"}, split_path=source)
    if (
        text_sha(source) != seal["split_sha256"]
        or [r["sample_id"] for r in tr.records] != seal["train_ids"]
        or len(tr.records) != 111
    ):
        raise ValueError("Different full training population")
    return seal, tr


def prepare():
    seal, tr = population()
    scales = train_scales(tr, FIX, equal_groups=True)
    full = {}
    for recipe in RECIPES:
        m = next(
            m for m in seal["members"] if m["recipe"] == recipe and m["seed"] == SEED
        )
        path = ROOT / m["checkpoint"]
        if sha(path) != m["weights_sha256"] or scales != m["scale_info"]:
            raise ValueError(
                "Full-data scales or weights differ from the frozen member"
            )
        full[recipe] = {
            k: m[k]
            for k in (
                "checkpoint",
                "weights_sha256",
                "initial_sha256",
                "steps",
                "selected_step",
                "seed",
            )
        }
    observed = []
    for r in tr.records:
        sim = doc(
            ROOT / "artifacts/g7_reference/labels" / r["sample_id"] / "result.json"
        )
        observed.append(
            {
                k: r[k]
                for k in (
                    "sample_id",
                    "group_id",
                    "family",
                    "mask_sha256",
                    "fields_sha256",
                )
            }
            | {"drop": sim["drop"]}
        )
    chosen = []
    for family in ("QSGS", "RSPM"):
        ranked = sorted(
            (r for r in observed if r["family"] == family),
            key=lambda r: (r["drop"], r["sample_id"]),
        )
        for quartile in range(4):
            i = len(ranked) * (2 * quartile + 1) // 8
            chosen.append(
                {
                    **ranked[i],
                    "rank_one_based": i + 1,
                    "qualified_in_family": len(ranked),
                    "quartile": quartile + 1,
                }
            )
    if len({r["group_id"] for r in chosen}) != 8:
        raise ValueError("Distinct training groups required")
    plan = {
        "scope": "Post-confirmation mechanism diagnostic on training labels only. The prior scientific selection and confirmation results stay fixed.",
        "selection_sha256_lf": text_sha(BASE),
        "full_split_sha256_lf": seal["split_sha256"],
        "scale_info": scales,
        "selection_rule": "Within each qualified training family, sort ascending native double-precision tap drop, then sample ID. Select zero-index floor(N*(2q+1)/8) for q=0,1,2,3.",
        "rows": chosen,
        "seed": SEED,
        "steps": STEPS,
        "batch": 8,
        "full_models": full,
        "fit": "All eight observations per update with torch.randperm(8, seed=42*100000+step), AdamW LR=.002 to .0001 cosine, weight_decay=.0001, clip_grad_norm=2. Exact original pressure normalization and mixed-loss floors from all 111 training groups. Terminal update 3200 is the primary diagnostic. No validation or early selection.",
        "metrics": "Per case on port-connected fluid core x[16:144], ordinary relative L2 and RMSE. Absolute and ordinary relative upstream-minus-downstream fixed-tap drop errors. Casewise arithmetic means. Identical CPU float32 inference for both stored small and formal full-data members, float64 metric reduction.",
        "cost_limit_s": LIMIT,
        "formal_update_count": 3200,
        "eight_case_presentations_per_member": 25600,
    }
    if REG.exists() and doc(REG) != plan:
        raise ValueError(
            "Interpolation registration already exists with different inputs"
        )
    json_save(REG, plan)
    print([r["sample_id"] for r in chosen], flush=True)


def inputs(reg):
    _seal, tr = population()
    if (
        text_sha(BASE) != reg["selection_sha256_lf"]
        or train_scales(tr, FIX, equal_groups=True) != reg["scale_info"]
    ):
        raise ValueError("Changed data or training scales")
    mapping = {r["sample_id"]: i for i, r in enumerate(tr.records)}
    tiny = compact(tr, [mapping[r["sample_id"]] for r in reg["rows"]])
    for a, b in zip(tiny.records, reg["rows"], strict=True):
        if (
            a["fields_sha256"] != b["fields_sha256"]
            or a["mask_sha256"] != b["mask_sha256"]
        ):
            raise ValueError("Interpolation inputs have changed")
    return tiny


def train_member(recipe, tiny, reg, deadline):
    dest = RELEASE / f"{recipe}-terminal.pt"
    done = REPORT / f"{recipe}-fit.json"
    if done.exists():
        r = doc(done)
        if r["protocol_sha256"] != text_sha(REG) or r["weight_sha256"] != sha(dest):
            raise ValueError("Conflicting completed small fit")
        return r
    start = time.perf_counter()
    torch_setup(SEED)
    data = tiny.scaled_to(reg["scale_info"]["scale"], "cuda")
    net = Predictor(recipe, 128).cuda().train()
    init = tensor_state_sha(net)
    if init != reg["full_models"][recipe]["initial_sha256"]:
        raise ValueError("Different initial weights")
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, STEPS, eta_min=0.0001)
    order = hashlib.sha256()
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, STEPS + 1):
        if time.monotonic() > deadline:
            raise TimeoutError("Interpolation GPU sub-budget reached")
        ids = torch.randperm(
            8, generator=torch.Generator().manual_seed(SEED * 100000 + step)
        )
        order.update(ids.numpy().astype("<i8").tobytes())
        optim.zero_grad(set_to_none=True)
        pred = net(data.x[ids])
        loss = loss_for(
            recipe, FIX, pred, data.p[ids], data.active[ids], reg["scale_info"]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        optim.step()
        sched.step()
        if step == 1 or step % 160 == 0:
            losses.append(
                {"update": step, "batch_loss_before_update": float(loss.detach())}
            )
    torch.cuda.synchronize()
    atomic_weights(
        dest,
        {
            "state": {k: v.cpu() for k, v in net.state_dict().items()},
            "recipe": recipe,
            "scale": reg["scale_info"]["scale"],
            "height": 128,
            "terminal_update": STEPS,
            "protocol_sha256": text_sha(REG),
        },
    )
    record = {
        "recipe": recipe,
        "checkpoint": dest.relative_to(ROOT).as_posix(),
        "weight_sha256": sha(dest),
        "protocol_sha256": text_sha(REG),
        "initial_sha256": init,
        "order_sha256": order.hexdigest(),
        "updates": STEPS,
        "wall_s": time.perf_counter() - start,
        "peak_cuda_allocated_B": torch.cuda.max_memory_allocated(),
        "losses": losses,
        "training_code_sha256": text_sha(Path(__file__)),
    }
    json_save(done, record)
    print(recipe, record["wall_s"], losses[-1], flush=True)
    return record


def train():
    prior = sum(doc(p)["wall_seconds"] for p in JOBS.glob(STAGE + "-*.json"))
    deadline = time.monotonic() + LIMIT - prior - 10
    with gpu_job(STAGE):
        reg = doc(REG)
        tiny = inputs(reg)
        fits = [train_member(recipe, tiny, reg, deadline) for recipe in RECIPES]
        if (
            fits[0]["initial_sha256"] != fits[1]["initial_sha256"]
            or fits[0]["order_sha256"] != fits[1]["order_sha256"]
        ):
            raise ValueError("Unmatched seed/order in small fits")


def publish(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f"Conflicting artifact {path}")
        return
    with path.open("xb") as dst:
        dst.write(raw)


def evaluate(output_dir=None):
    reg = doc(REG)
    tiny = inputs(reg)
    truth = []
    for r in tiny.records:
        path = ROOT / "artifacts/g7_reference/labels" / r["sample_id"] / "fields.npz"
        with np.load(path, allow_pickle=False) as f:
            truth.append(f["pressure"].astype("f8"))
    truth = np.stack(truth)
    active = tiny.active.numpy()[:, FIX.core]
    n = active.sum((1, 2))
    core_true = truth[:, FIX.core]
    rms = np.sqrt((core_true**2 * active).sum((1, 2)) / n)

    def drop(x):
        return x[:, FIX.upstream].mean((1, 2), dtype="f8") - x[:, FIX.downstream].mean(
            (1, 2), dtype="f8"
        )

    delta = drop(truth)
    np.testing.assert_allclose(
        delta, [r["drop"] for r in reg["rows"]], rtol=1e-10, atol=1e-16
    )
    rows = []
    arrays = {"sample_id": np.array([r["sample_id"] for r in tiny.records])}
    for recipe in RECIPES:
        fit = doc(REPORT / f"{recipe}-fit.json")
        for kind, m, h in (
            ("eight_terminal", fit, "weight_sha256"),
            ("formal_selected", reg["full_models"][recipe], "weights_sha256"),
        ):
            path = ROOT / m["checkpoint"]
            if sha(path) != m[h]:
                raise ValueError("Checkpoint digest mismatch")
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["scale"] != reg["scale_info"]["scale"] or ck["recipe"] != recipe:
                raise ValueError("Checkpoint scale or method mismatch")
            net = Predictor(recipe, 128).eval()
            net.load_state_dict(ck["state"])
            with torch.inference_mode():
                p = (net(tiny.x) * ck["scale"]).numpy()
            arrays[f"{kind}_{recipe}"] = p
            p = p.astype("f8")
            error = p[:, FIX.core] - core_true
            rmse = np.sqrt((error**2 * active).sum((1, 2)) / n)
            predicted = drop(p)
            for i, r in enumerate(reg["rows"]):
                rows.append(
                    {
                        **{
                            k: r[k]
                            for k in (
                                "sample_id",
                                "family",
                                "quartile",
                                "rank_one_based",
                            )
                        },
                        "recipe": recipe,
                        "fit": kind,
                        "true_drop": delta[i],
                        "pred_drop": predicted[i],
                        "core_rmse": rmse[i],
                        "core_relative_l2": rmse[i] / rms[i],
                        "drop_absolute": abs(predicted[i] - delta[i]),
                        "drop_relative": abs(predicted[i] - delta[i]) / abs(delta[i]),
                    }
                )
    output = RELEASE / "reloaded-fields.npz"
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    df = pd.DataFrame(rows)
    metrics = ["core_rmse", "core_relative_l2", "drop_absolute", "drop_relative"]
    summary = df.groupby(["recipe", "fit"])[metrics].mean()
    tables = {
        "per_case.csv": df.to_csv(index=False, lineterminator="\n").encode(),
        "means.csv": summary.to_csv(lineterminator="\n").encode(),
    }
    manifest = REPORT / "release.json"
    if manifest.exists():
        release = doc(manifest)
        if (
            text_sha(REG) != release["protocol_sha256"]
            or any(sha(ROOT / key) != h for key, h in release["files"].items())
            or any(
                text_sha(REPORT / key) != h
                for key, h in release["tables_sha256_lf"].items()
            )
        ):
            raise ValueError("Changed published interpolation release")
        with np.load(output, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or not np.array_equal(
                saved["sample_id"], arrays["sample_id"]
            ):
                raise ValueError(
                    "Different enrollment in the frozen interpolation output"
                )
            differences = {
                k: float(np.max(np.abs(v.astype("f8") - saved[k].astype("f8"))))
                for k, v in arrays.items()
                if k != "sample_id"
            }
        comparison = {
            "original_release_sha256_lf": text_sha(manifest),
            "same_npz_bytes": hashlib.sha256(buffer.getvalue()).hexdigest()
            == sha(output),
            "max_abs_field_difference": differences,
            "table_bytes_equal_lf": {
                k: hashlib.sha256(v).hexdigest() == release["tables_sha256_lf"][k]
                for k, v in tables.items()
            },
        }
        if output_dir is not None:
            output_dir = output_dir.resolve()
            if output_dir.exists() and any(output_dir.iterdir()):
                raise ValueError("Use a new or empty directory for replay outputs")
            output_dir.mkdir(parents=True, exist_ok=True)
            publish(output_dir / output.name, buffer.getvalue())
            for key, raw in tables.items():
                publish(output_dir / key, raw)
            json_save(output_dir / "comparison.json", comparison)
        print(json.dumps(comparison, indent=2))
        if any(differences.values()) or not all(
            comparison["table_bytes_equal_lf"].values()
        ):
            raise ValueError("Replay differs from the frozen fields or tables")
        return
    if output_dir is not None:
        raise ValueError("A published release is required before independent replay")
    publish(output, buffer.getvalue())
    for k, v in tables.items():
        publish(REPORT / k, v)
    logs = {p.name: doc(p) for p in JOBS.glob(STAGE + "-*.json")}
    json_save(
        REPORT / "release.json",
        {
            "protocol_sha256": text_sha(REG),
            "files": {
                str(p.relative_to(ROOT).as_posix()): sha(p)
                for p in [output, *[RELEASE / f"{k}-terminal.pt" for k in RECIPES]]
            },
            "gpu_jobs": logs,
            "tables_sha256_lf": {k: text_sha(REPORT / k) for k in tables},
            "score_code_sha256": text_sha(Path(__file__)),
        },
    )
    print(summary.to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "train", "evaluate"))
    cli.add_argument(
        "--output",
        type=Path,
        help="New/empty directory for an evaluated release replay",
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.stage == "evaluate":
        evaluate(args.output)
    elif args.output is not None:
        cli.error("--output is for evaluate")
    else:
        {"prepare": prepare, "train": train}[args.stage]()
