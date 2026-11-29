"""Cross-check row assignments, archived predictions and the four shared GPU receipts."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dual_b_models import NAMES

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"


def read(path):
    return json.loads(path.read_bytes())


def verify():
    a = pd.read_csv(REPORT / "dual_a_cpu/manifest.csv")
    tr, va = (a[a.split.eq(s)] for s in ["train", "validation"])
    assert (len(tr), tr.group.nunique(), len(va)) == (1311, 1307, 157)
    assert set(tr.group).isdisjoint(va.group)
    a_deep = REPORT / "dual_a_deep/combined"
    for model in ["smooth_fill", "combined_fill", "combined_fill_sdf", "combined_unet"]:
        evaluated = pd.read_csv(a_deep / f"{model}.csv")
        assert set(zip(evaluated.domain, evaluated.row, evaluated.group)) == set(
            zip(va.domain, va.row, va.group)
        )
    tab = REPORT / "dual_b_models/final_stb"
    manifest = ROOT / "data/metadata/dual_b_rows_stb.tsv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    audit = pd.read_csv(manifest, sep="\t")
    split = pd.read_csv(tab / "split_features.csv").set_index("sample_id")
    assert split.index.is_unique
    assert set(audit.sample_id) == set(split.index)
    syn = split[split.role.eq("synthetic")]
    assert syn.groupby("group").split.nunique().max() == 1
    assert syn.groupby("d4").split.nunique().max() == 1
    assert syn.eligible.sum() == 4497 and not syn.tier.eq(1).any()
    assert syn[syn.eligible].groupby("split").size().to_dict() == {
        "train": 3147,
        "dev": 675,
        "internal": 675,
    }
    assert set(split[split.split.eq("train")].role) == {"synthetic"}
    assert pd.read_csv(tab / "near_pairs.csv").empty
    replays = 0
    for folder in [tab, tab / "log_target"]:
        run = read(folder / "run.json")
        assert run["manifest_sha256"] == digest
        pred = pd.read_csv(folder / "predictions.csv.gz")
        for (cohort, exp, name, target), part in pred.groupby(
            ["cohort", "experiment", "model", "target_transform"]
        ):
            assert part.sample_id.is_unique
            path = folder / "fits" / f"{cohort}_{exp}_{name}_{target}.joblib"
            saved = joblib.load(path)
            cols = NAMES[:1] if name == "porosity_ridge" else NAMES
            raw = saved.predict(split.loc[part.sample_id, cols])
            fresh = np.exp(raw) if target == "log" else raw
            np.testing.assert_allclose(fresh, part.predicted_k, rtol=1e-9, atol=1e-14)
            replays += len(part)
    receipts = [read(a_deep / "gpu_receipt.json")]
    for name in ["small_cnn", "resnet18", "vgg19_control"]:
        folder = REPORT / "dual_b_neural" / name
        (rc,) = folder.glob("receipt_*.json")
        receipts.append(read(rc))
        observed = pd.read_csv(folder / "scored.csv")
        assert observed.sample_id.is_unique
        expected = set(
            split[split.eligible & split.split.isin(["dev", "internal"])].index
        )
        expected.update(split.index[~split.role.eq("synthetic")])
        assert expected == set(observed.sample_id)
        merged = observed.merge(
            audit, on="sample_id", validate="1:1", suffixes=("_eval", "_source")
        )
        assert np.array_equal(merged.tier_eval, merged.tier_source)
        assert np.allclose(merged.published_k_eval, merged.published_k_source)
        assert np.isfinite(merged.predicted_k).all()
        assert read(folder / "cost.json")["train_rows"] == 3147
    assert all(r["exit_code"] == 0 and r["status"] == "complete" for r in receipts)
    seconds = {r["job_id"]: r["gpu_wall_seconds"] for r in receipts}
    assert len(seconds) == 4 and sum(seconds.values()) < 3 * 3600
    result = {
        "pressure_training_rows": len(tr),
        "pressure_training_groups": tr.group.nunique(),
        "published_scalar_training_rows": 3147,
        "verified_permeability_training_rows": 0,
        "fitted_tabular_predictions_replayed": replays,
        "final_synthetic_manifest_sha256": digest,
        "gpu_seconds": seconds,
        "total_gpu_seconds": sum(seconds.values()),
    }
    (REPORT / "dual_task_verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    verify()
