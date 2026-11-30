"""Freeze and audit the b91f54f experiment. Run inside the dual-task worktree.

python scripts/final_audit_results.py --sandstone ../repo/data/raw
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from dual_b_models import NAMES, LGBMRegressor
from final_audit_geometry import (
    HISTORICAL_MANIFESTS,
    META,
    OUT,
    ROOT,
    geometry,
    require,
    sha,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE = "b91f54f"
REPORT = ROOT / "reports"


def read(path):
    return json.loads(path.read_bytes())


def csv(path, **kw):
    return pd.read_csv(path, keep_default_na=False, **kw)


def eq(x, y, msg):
    np.testing.assert_allclose(x, y, rtol=1e-8, atol=3e-14, err_msg=msg, equal_nan=True)


def freeze():
    """Bind canonical Git content and independently match the bytes on disk (LF/CRLF)."""
    history = {
        "data/metadata/" + stem + ".json"
        for manifests in HISTORICAL_MANIFESTS.values()
        for stem in manifests
    }
    models = []
    entries = (
        subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "-z",
                BASE,
                "--",
                "data/metadata",
                "reports",
                "scripts",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    for entry in dict.fromkeys(entries):
        if not entry:
            continue
        meta, name = entry.split("\t", 1)
        if not (
            name in history
            or name.startswith(
                ("reports/dual_", "data/metadata/dual_", "scripts/dual_")
            )
            or name
            in (
                "data/metadata/adam_v2_selection.json",
                "data/metadata/g7_split_expanded_024.json",
                "data/metadata/adam_v2_file_inventory.tsv",
                "data/metadata/mendeley-v2.json",
            )
        ):
            continue
        path = ROOT / name
        _mode, _kind, oid = meta.split()
        raw = path.read_bytes()
        canonical = raw

        def blob_id(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

        if blob_id(raw) != oid:
            canonical = raw.replace(b"\r\n", b"\n")
        require(
            blob_id(canonical) == oid, f"Working artifact differs from {BASE}: {name}"
        )
        models.append(
            {
                "path": name,
                "basis": BASE,
                "bytes": len(canonical),
                "sha256": hashlib.sha256(canonical).hexdigest(),
                "git_object": oid,
            }
        )
    for item in read(META / "dual_b_author_files.json"):
        name = "artifacts/dual_b_author/" + item["path"]
        require(sha(ROOT / name) == item["sha256"], name)
        models.append(
            {
                "path": name,
                "basis": "Adam v2 publisher bytes",
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "git_object": "",
            }
        )
    pd.DataFrame(models).sort_values("path").to_csv(
        OUT / "frozen_files.csv", index=False
    )
    return len(models)


class Catalog:
    def __init__(self):
        self.sets = {}
        self.models = []

    def cohort(self, ids):
        ids = tuple(sorted(ids))
        require(len(ids) == len(set(ids)), "Duplicate sample in cohort")
        key = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        self.sets[key] = ids
        return key

    def add(self, tag, train, dev, evaluation, artifact, use, group_map):
        for ids in (train, dev, evaluation):
            require(len(ids) == len(set(ids)), f"Duplicate membership {tag}")
        t, d, e = [set(ids) for ids in (train, dev, evaluation)]
        require(not (t & e), f"Fitted on evaluation {tag}")
        # dev may have participated in final full-data A refits or in a scored metric panel.
        require(
            {group_map[i] for i in t}.isdisjoint(group_map[i] for i in e),
            f"Group leakage {tag}",
        )
        self.models.append(
            {
                "model": tag,
                "checkpoint": artifact,
                "fit_rows": len(t),
                "fit_groups": len({group_map[i] for i in t}),
                "selection_or_calibration_check_rows": len(d),
                "scoring_rows": len(e),
                "fit_id_list": self.cohort(t),
                "selection_or_check_id_list": self.cohort(d),
                "score_id_list": self.cohort(e),
                "fit_intersection_selection": len(t & d),
                "score_intersection_selection": len(e & d),
                "usage": use,
            }
        )

    def save(self):
        pd.DataFrame(self.models).to_csv(OUT / "model_memberships.csv", index=False)
        rows = [(k, i) for k, ids in self.sets.items() for i in ids]
        pd.DataFrame(rows, columns=["list_sha256", "sample_id"]).to_csv(
            OUT / "cohort_ids.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )


def pressure(catalog):
    root = REPORT / "dual_a_cpu"
    m = csv(root / "manifest.csv")
    m["sample"] = m.file + "#" + m.row.astype(str)
    lookup = dict(zip(zip(m.domain, m.group_split, m.row), m["sample"]))
    groups = m.set_index("sample").group.to_dict()
    train = m[m.split == "train"]
    test = m[m.split == "validation"]
    inner = train[train.group_split == "internal_train"]
    dev = train[train.group_split == "internal_dev"]
    scores = csv(root / "scores.csv")
    summary = csv(root / "summary.csv").set_index(["fit", "model", "domain"])
    fits = read(root / "run.json")["fits"]
    for (fit, model), part in scores.groupby(["fit", "model"]):
        fitting = (
            inner
            if fit == "internal_group"
            else train
            if fit == "combined"
            else train[train.domain == fit]
        )
        ev = dev if fit == "internal_group" else test
        tags = part.file + "#" + part.row.astype(str)
        require(
            set(tags) == set(ev["sample"])
            and len(tags) == len(ev)
            and tags.map(groups).eq(part.group).all(),
            "POD score mismatch",
        )
        require(
            fits[fit]["train_rows"] == len(fitting)
            and sha(root / (fit + ".npz")) == fits[fit]["archive_sha256"],
            fit,
        )
        for domain, g in part.groupby("domain"):
            row = summary.loc[(fit, model, domain)]
            for k in (
                "fluid_rmse",
                "fluid_relative_l2",
                "drop_abs_error",
                "encoded_rmse",
                "encoded_relative_l2",
                "core_fluid_rmse",
            ):
                eq(
                    [g[k].mean(), g[k].median(), g[k].quantile(0.9)],
                    [row[k + "_mean"], row[k + "_p50"], row[k + "_p90"]],
                    k,
                )
        catalog.add(
            f"A/CPU/{fit}/{model}",
            [] if model == "zero" else fitting["sample"],
            [],
            tags,
            "" if model == "zero" else f"reports/dual_a_cpu/{fit}.npz",
            "Constant zero"
            if model == "zero"
            else "Fixed fit; official validation or inner group diagnostic as assigned",
            groups,
        )
    deep = REPORT / "dual_a_deep"
    d = deep / "combined"
    terminal = csv(d / "summary.csv").set_index(["model", "domain"])

    def check_deep(part, split):
        ids = [lookup[(r.domain, split, r.row)] for r in part.itertuples()]
        require(all(groups[i] == g for i, g in zip(ids, part.group)), split)
        expect = dev if split == "internal_dev" else test
        require(len(ids) == len(expect) and set(ids) == set(expect["sample"]), split)
        return ids

    trials = read(d / "cnn_tuning.json")
    for trial in trials:
        lr = trial["lr"]
        vals = csv(d / f"tuning-{lr}.csv")
        ids = check_deep(vals, "internal_dev")
        eq(vals.fluid_rmse.mean(), trial["dev_rmse"], f"U-Net tuning {lr}")
        require(trial["train_rows"] == len(inner), str(lr))
        catalog.add(
            f"A/U-Net internal trial {lr}",
            inner["sample"],
            ids,
            ids,
            "",
            "LR selection trial; intermediate weights not archived",
            groups,
        )
    for name in terminal.index.get_level_values("model").unique():
        vals = csv(d / f"{name}.csv")
        ids = check_deep(vals, "official_validation")
        fitting = train[train.domain == "smooth"] if name == "smooth_fill" else train
        cfg = read(d / f"{name}.json")
        require(
            cfg["train_rows"] == len(fitting)
            and cfg["checkpoint_sha256"] == sha(d / f"{name}.pt"),
            name,
        )
        if name == "combined_unet":
            eq(cfg["lr"], min(trials, key=lambda r: r["dev_rmse"])["lr"], name)
        for dom, g in vals.groupby("domain"):
            row = terminal.loc[(name, dom)]
            for k in (
                "fluid_rmse",
                "fluid_relative_l2",
                "drop_abs_error",
                "encoded_rmse",
            ):
                eq(
                    [g[k].mean(), g[k].quantile(0.9)],
                    [row[k + "_mean"], row[k + "_p90"]],
                    k,
                )
        catalog.add(
            f"A/new/{name}",
            fitting["sample"],
            dev["sample"] if name == "combined_unet" else [],
            ids,
            f"reports/dual_a_deep/combined/{name}.pt",
            "Final full refit; U-Net LR chosen on internal dev; official files scored after fit",
            groups,
        )
    hist = read(deep / "metrics.json")
    vals = csv(deep / "validation.csv")
    for (name, mode), g in vals.groupby(["model", "geometry"]):
        info = hist["models"][name]
        fitting = train[train.domain == info["train_domain"]]
        require(
            len(fitting) == info["train_rows"]
            and sha(deep / "weights" / (name + ".pt"))
            == info["inference_bundle_sha256"],
            name,
        )
        ids = check_deep(g, "official_validation")
        for dom, part in g.groupby("domain"):
            rec = hist["metrics"][f"{name}/{dom}/{mode}"]
            eq(
                [
                    part.fluid_rmse.mean(),
                    part.fluid_relative_l2.mean(),
                    part.drop_abs_error.mean(),
                ],
                [rec["mean_fluid_rmse"], rec["mean_fluid_rel_l2"], rec["drop_mae"]],
                name,
            )
        catalog.add(
            f"A/legacy/{name}/{mode}",
            fitting["sample"],
            test.loc[test.domain == info["train_domain"], "sample"],
            ids,
            f"reports/dual_a_deep/weights/{name}.pt",
            "Historical training monitored its own official dev; replay uses terminal epoch 5",
            groups,
        )


def numeric(part):
    k = part.published_k.to_numpy(dtype=float)
    p = part.predicted_k.to_numpy(dtype=float)
    err = p - k
    pos = p > 0
    return {
        "n": len(k),
        "mae": abs(err).mean(),
        "mape_pct": (abs(err) / k).mean() * 100,
        "r2": 1 - (err**2).sum() / ((k - k.mean()) ** 2).sum()
        if k.min() != k.max()
        else np.nan,
        "nonpositive_predictions": int((~pos).sum()),
        "log_mae_positive": abs(np.log(p[pos]) - np.log(k[pos])).mean()
        if pos.any()
        else np.nan,
    }


def compare(actual, record, mapping):
    for key, column in mapping.items():
        y = record[column]
        eq(actual[key], np.nan if y == "" else float(y), key)


def permeability(catalog):
    root = REPORT / "dual_b_models"
    canonical = None
    total_panels = 0
    refit_count = 0
    max_diff = 0.0
    for scope, base in [("archived_PIL", root), ("final_stb", root / "final_stb")]:
        f = csv(base / "split_features.csv", float_precision="round_trip").set_index(
            "sample_id", drop=False
        )
        a = csv(
            META
            / ("dual_b_rows_stb.tsv" if scope == "final_stb" else "dual_b_rows.tsv"),
            sep="\t",
        ).set_index("sample_id")
        groups = f.group.to_dict()
        t = f[(f.split == "train") & f.eligible]
        v = f[(f.split == "internal") & f.eligible]
        diagnostic = (
            a.reason == "documented_continuity_tolerance_failed"
        ) & a.role.isin(["external", "external_dev"])
        ordinary = f.eligible & f.split.isin(
            ["dev", "internal", "external", "external_dev"]
        )
        score = f.loc[ordinary | diagnostic]
        for tr_name, folder in [("raw", base), ("log", base / "log_target")]:
            pr = csv(folder / "predictions.csv.gz")
            cost = csv(folder / "costs.csv").set_index("fit")
            metrics = csv(folder / "metrics.csv")
            require(len(pr.groupby(["experiment", "model"])) == 15, "missing fit")
            for (exp, name), part in pr.groupby(["experiment", "model"]):
                train, ev = t, score
                if exp == "unseen_folder5":
                    train = t[~t.folder.str.endswith("5")]
                    ev = v[v.folder.str.endswith("5")]
                elif exp.startswith("unseen_"):
                    family = exp.removeprefix("unseen_")
                    train = t[t.family != family]
                    ev = v[v.family == family]
                tag = f"published_sensitivity_{exp}_{name}_{tr_name}"
                check = cost.loc[tag]
                ids = part.sample_id
                require(
                    check.train_n == len(train)
                    and check.eval_n == len(ev)
                    and len(part) == len(ev)
                    and set(ids) == set(ev.index),
                    tag,
                )
                ordered = a.loc[ids]
                eq(ordered.published_k, part.published_k, tag)
                require(np.array_equal(ordered.tier, part.tier), tag)
                expected_split = f.loc[ids, "split"].astype(str).to_numpy().copy()
                expected_split = np.where(
                    diagnostic.loc[ids],
                    expected_split + "_failed_continuity",
                    expected_split,
                )
                require(np.array_equal(expected_split, part.split), tag)
                for r in metrics[
                    (metrics.experiment == exp) & (metrics.model == name)
                ].to_dict("records"):
                    group = part[part.split == r["split"]]
                    if r["level"] != "all":
                        group = group[group[r["level"]] == r["stratum"]]
                    stat = numeric(group)
                    compare(stat, r, {k: k for k in stat})
                    total_panels += 1
                if scope == "final_stb":
                    features = NAMES[:1] if name == "porosity_ridge" else NAMES
                    estimator = (
                        LGBMRegressor(
                            n_estimators=180,
                            num_leaves=15,
                            learning_rate=0.05,
                            min_child_samples=15,
                            random_state=42,
                            n_jobs=1,
                            deterministic=True,
                            force_col_wise=True,
                            verbosity=-1,
                        )
                        if name == "lightgbm"
                        else make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                    )
                    target = a.loc[train.index, "published_k"].to_numpy()
                    estimator.fit(
                        train[features], np.log(target) if tr_name == "log" else target
                    )
                    fresh = estimator.predict(f.loc[ids, features])
                    if tr_name == "log":
                        fresh = np.exp(fresh)
                    eq(
                        fresh,
                        part.predicted_k,
                        tag + " independent training-only refit",
                    )
                    max_diff = max(
                        max_diff, float(np.max(abs(fresh - part.predicted_k)))
                    )
                    refit_count += len(ids)
                checkpoint = (
                    (folder / "fits" / (tag + ".joblib")).relative_to(ROOT).as_posix()
                )
                require(
                    (ROOT / checkpoint).stat().st_size == int(check.model_bytes),
                    checkpoint,
                )
                catalog.add(
                    f"B/{scope}/{tag}",
                    train.index,
                    [],
                    ids,
                    checkpoint,
                    "Fixed feature model; raw/log protocols reviewed in earlier analysis",
                    groups,
                )
        if scope == "final_stb":
            canonical = (f, a)
    f, a = canonical
    neural = REPORT / "dual_b_neural"
    metric = csv(neural / "metrics.csv")
    train = f[(f.split == "train") & f.eligible]
    dev = f[(f.split == "dev") & f.eligible]
    internal = f[(f.split == "internal") & f.eligible]
    external = f[f.role != "synthetic"]
    expected = set(dev.index) | set(internal.index) | set(external.index)
    for name in ("small_cnn", "resnet18", "vgg19_control"):
        d = neural / name
        pred = csv(d / "scored.csv")
        require(set(pred.sample_id) == expected and len(pred) == len(expected), name)
        labels = a.loc[pred.sample_id]
        eq(labels.published_k, pred.published_k, name)
        require(
            np.array_equal(labels.tier, pred.tier)
            and np.array_equal(f.loc[pred.sample_id, "split"], pred.split),
            name,
        )
        for r in metric[metric.model == name].to_dict("records"):
            sub = pred[(pred.split == r["split"]) & (pred.tier == r["tier"])]
            if r["dimension"] != "all":
                sub = sub[sub[r["dimension"]] == r["value"]]
            compare(
                numeric(sub),
                r,
                {
                    "mae": "mae",
                    "mape_pct": "mape_pct",
                    "r2": "r2",
                    "n": "n",
                    "nonpositive_predictions": "nonpositive",
                    "log_mae_positive": "log_mae_on_positive",
                },
            )
            total_panels += 1
        cost = read(d / "cost.json")
        run = read(d / "run.json")
        require(
            cost["selected_epoch"] == np.argmin(run["dev_mae_by_epoch"]) + 1
            and run["counts"]["train"] == len(train),
            name,
        )
        eq(
            numeric(pred[pred.split == "dev"])["mae"],
            min(run["dev_mae_by_epoch"]),
            name,
        )
        catalog.add(
            f"B/image/{name}",
            train.index,
            dev.index,
            pred.sample_id,
            f"reports/dual_b_neural/{name}/best.pt",
            "Dev chooses epoch and is included in scored panels; internal and external are score-only",
            groups,
        )
    autor = REPORT / "dual_b_author"
    cal = read(autor / "calibration.json")
    rows = csv(autor / "calibration_rows.csv")
    tr = rows[rows.split == "train"]
    dv = rows[rows.split == "dev"]
    require(
        set(tr.sample_id) <= set(train.index) and set(dv.sample_id) <= set(dev.index),
        "Author calibration on other rows",
    )
    for m in cal["models"]:
        name = m["model"]
        pred = csv(autor / (name + "_dev.csv")).rename(
            columns={"k": "published_k", "estimated_k": "predicted_k"}
        )
        require(
            set(pred.sample_id) == set(dv.sample_id)
            and len(pred) == len(dv)
            and not m["screen_pass"],
            name,
        )
        eq(pred.published_k, a.loc[pred.sample_id, "published_k"], name)
        compare(
            numeric(pred),
            m["dev"],
            {
                "mae": "mae",
                "r2": "r2",
                "mape_pct": "mape_pct",
                "log_mae_positive": "mae_log",
            },
        )
        catalog.add(
            f"B/author_calibration/{name}",
            tr.sample_id,
            dv.sample_id,
            pred.sample_id,
            f"artifacts/dual_b_author/{name}",
            "Calibration only. Original network training IDs unknown. Development screen failed, zero external scores.",
            groups,
        )
    return {
        "recomputed_metric_strata": total_panels,
        "independently_refitted_predictions": refit_count,
        "refit_max_abs_error": max_diff,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandstone", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    historical = {}
    for label, row in read(REPORT / "dual_a_deep/metrics.json")["models"].items():
        path = args.sandstone.resolve().parent.parent / row["original_checkpoint"]
        status = "optional original absent; bundled inference checkpoint independently verified"
        if path.is_file():
            require(sha(path) == row["original_checkpoint_sha256"], str(path))
            status = "verified"
        historical[label] = {
            "path_in_source_checkout": row["original_checkpoint"],
            "sha256": row["original_checkpoint_sha256"],
            "original_status": status,
        }
    count = freeze()
    g = geometry(args.sandstone)
    (OUT / "geometry.json").write_text(
        json.dumps(g, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    cat = Catalog()
    pressure(cat)
    panels = permeability(cat)
    cat.save()
    result = {
        "base_revision": subprocess.check_output(
            ["git", "rev-parse", BASE], cwd=ROOT, text=True
        ).strip(),
        "canonical_files_verified": count,
        "historical_original_weights": historical,
        "model_use_records": len(cat.models),
        "distinct_row_lists": len(cat.sets),
        "permeability_check": panels,
    }
    (OUT / "verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
