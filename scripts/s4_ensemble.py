"""Audit the three official final FNO members in each capacity class."""

import argparse
import json
import time
import uuid

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from inference import predict_fields
from s4_register import REGISTRY, digest, read
from s4_protocol import decode_density, field_observables
from smoke import ROOT, revision
from s4_infer import load_artifact


def rank(score, error):
    n = len(score)
    k = int(np.ceil(n / 10))
    hi = lambda a: np.argsort(-np.asarray(a), kind="stable")[:k]
    return {
        "rho": float(spearmanr(score, error).statistic),
        "top_hits": len(set(hi(score)) & set(hi(error))),
        "k": k,
    }


def metrics(z, rho, truth, reference, fill):
    p = field_observables(rho, fill)
    t = field_observables(reference, fill)
    err = z.astype("float64") - truth
    dr = rho - reference
    return {
        "encoded_mse": float(np.mean(err**2)),
        "encoded_rel_l2": float(np.linalg.norm(err) / np.linalg.norm(truth)),
        "gauge_pressure_rmse": float(np.sqrt(np.mean(dr**2)) / 3),
        "gauge_relative_l2": float(np.linalg.norm(dr) / np.linalg.norm(reference - 1)),
        "density_difference": p["density_difference_lattice"],
        "drop": p["pressure_drop_lattice"],
        "reference_drop": t["pressure_drop_lattice"],
        "drop_ae": abs(p["pressure_drop_lattice"] - t["pressure_drop_lattice"]),
        "material_drop": p["material_pressure_drop_lattice"],
        "reference_material_drop": t["material_pressure_drop_lattice"],
        "material_drop_ae": abs(
            p["material_pressure_drop_lattice"] - t["material_pressure_drop_lattice"]
        ),
        "below_zero": float(np.mean(z < 0)),
        "above_one": float(np.mean(z > 1)),
    }


def evaluate(family, device, out):
    manifests = [read(REGISTRY / f"{family}-{seed}.json") for seed in (42, 43, 44)]
    configs = [m["full_training_config"] for m in manifests]
    if any(
        {k: v for k, v in c.items() if k not in {"code", "seeds"}}
        != {k: v for k, v in configs[0].items() if k not in {"code", "seeds"}}
        for c in configs
    ):
        raise ValueError("Unpaired protocol")
    networks = [
        load_artifact(REGISTRY / f"{family}-{seed}.json", device)[0]
        for seed in (42, 43, 44)
    ]
    data = ROOT / "data/raw/smooth_validation_2D.h5"
    official = read(ROOT / "data/metadata/s4_smooth.json")
    if digest(data) != official["sha256"]:
        raise ValueError("Wrong Smooth validation hash")
    records = []
    with h5py.File(data, "r") as f, h5py.File(out / f"{family}.h5", "x") as sink:
        bounds = manifests[0]["source_bounds"]
        transform = manifests[0]["target_transform_id"]
        if not np.array_equal(bounds, f["bounds"][:]):
            raise ValueError("Official source-truth bounds differ")
        decode = lambda arr: decode_density(arr, bounds, transform)
        n = len(f["name"])
        sink.attrs.update(
            data_sha256=digest(data),
            target_transform_id=transform,
            members=json.dumps([m["artifact_id"] for m in manifests]),
            field_axes="row,x,y",
        )
        keys = [m["artifact_id"] for m in manifests] + [
            "encoded_mean",
            "mean_member_density",
            "decoded_encoded_mean",
        ]
        for k in keys:
            sink.create_dataset(
                k,
                (n, 320, 256),
                dtype="f8" if "density" in k or "decoded" in k else "f4",
            )
        for i in range(0, n, 4):
            x = f["input/fill"][i : i + 4]
            z = np.stack([predict_fields(net, x, device)[:, 0] for net in networks])
            for k, field in zip(keys[:3], z, strict=True):
                sink[k][i : i + len(x)] = field
            for j, fill in enumerate(x[:, 0]):
                idx = i + j
                a = z[:, j].astype("float64")
                zbar = a.mean(0)
                densities = decode(a)
                rho = densities.mean(0)
                redecoded = decode(zbar)
                truth = f["output/p"][idx, 0]
                reference = decode(truth)
                sink["encoded_mean"][idx] = zbar
                sink["mean_member_density"][idx] = rho
                sink["decoded_encoded_mean"][idx] = redecoded
                base = {"row": idx, "name": f["name"].asstr()[idx], "family": family}
                members = []
                for m, field, density in zip(manifests, a, densities, strict=True):
                    row = metrics(field, density, truth, reference, fill)
                    records.append(dict(base, member=m["artifact_id"], **row))
                    members.append(row)
                record = metrics(zbar, rho, truth, reference, fill)
                record.update(
                    encoded_field_spread=float(np.sqrt(np.mean(a.std(0, ddof=0) ** 2))),
                    gauge_field_spread=float(
                        np.sqrt(np.mean(densities.std(0, ddof=0) ** 2)) / 3
                    ),
                    drop_spread=float(np.std([s["drop"] for s in members], ddof=0)),
                    decoded_encoded_mean_drop=field_observables(redecoded, fill)[
                        "pressure_drop_lattice"
                    ],
                    decode_order_density_rmse=float(
                        np.sqrt(np.mean((rho - redecoded) ** 2))
                    ),
                )
                records.append(dict(base, member="ensemble", **record))
    frame = pd.DataFrame(records)
    frame.to_parquet(out / f"{family}.parquet", index=False)
    result = {}
    for member, g in frame.groupby("member"):
        result[member] = {
            "encoded_rmse": np.sqrt(g.encoded_mse.mean()),
            "encoded_rel_l2": g.encoded_rel_l2.mean(),
            "gauge_pressure_rmse": np.sqrt(np.mean(g.gauge_pressure_rmse**2)),
            "gauge_relative_l2": g.gauge_relative_l2.mean(),
            "drop_mae": g.drop_ae.mean(),
            "material_drop_mae": g.material_drop_ae.mean(),
            "field_error_vs_drop": rank(np.sqrt(g.encoded_mse), g.drop_ae),
        }
    e = frame[frame.member == "ensemble"]
    result["diagnostics"] = {
        "drop_spread_vs_drop_error": rank(e.drop_spread, e.drop_ae),
        "encoded_spread_vs_encoded_rmse": rank(
            e.encoded_field_spread, np.sqrt(e.encoded_mse)
        ),
        "gauge_spread_vs_gauge_error": rank(
            e.gauge_field_spread, e.gauge_pressure_rmse
        ),
        "mean_abs_drop_between_decoding_orders": float(
            np.mean(abs(e["drop"] - e.decoded_encoded_mean_drop))
        ),
        "mean_density_rmse_between_orders": e.decode_order_density_rmse.mean(),
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    out = ROOT / "artifacts" / ("s4-ensemble-" + uuid.uuid4().hex[:10])
    out.mkdir()
    start = time.perf_counter()
    print(out, flush=True)
    result = {
        "code": revision(ROOT),
        "device": args.device,
        "data": "smooth_validation_2D.h5",
    }
    for family in ("standard", "compact"):
        result[family] = evaluate(family, args.device, out)
    result["seconds"] = time.perf_counter() - start
    result["upstream_commit"] = read(REGISTRY / "standard-42.json")["upstream_commit"]
    result["source_sha256"] = read(ROOT / "data/metadata/s4_smooth.json")["sha256"]
    result["readout_sha256"] = digest(ROOT / "data/metadata/s4_readouts.json")
    result["script_sha256"] = digest(ROOT / "scripts/s4_ensemble.py")
    result["weights_sha256"] = {
        p.stem: read(p)["weights_sha256"] for p in REGISTRY.glob("*.json")
    }
    result["output_sha256"] = {
        p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
