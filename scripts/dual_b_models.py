"""Evaluate published Adam K using native geometry and frozen, ordinal-grouped splits."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from dual_b_near import near_pairs
from g7_geometry import descriptors as native_descriptors
from g7_scoring import descriptors as five_features
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
REPORT = ROOT / "reports/dual_b_models"
NAMES = ["porosity", "min_open", "harmonic_open", "interfaces", "clearance"]
FAMILIES = ["QSGS", "RSPM", "Voronoi"]
if (ROOT / "artifacts/dual_b_deps/packages").is_dir():
    sys.path.insert(0, str(ROOT / "artifacts/dual_b_deps/packages"))
from lightgbm import LGBMRegressor


def extract_geometry(row, corrections=None):
    raw = (ROOT / row.geometry_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row.geometry_sha256:
        raise ValueError(f"Wrong geometry bytes for {row.sample_id}")
    if corrections is not None:
        from dual_b_pixels import solid_mask

        solid = np.rot90(solid_mask(raw, row._asdict(), corrections), -1)
    else:
        with Image.open(io.BytesIO(raw)) as image:
            if image.mode == "RGB" and np.ptp(np.asarray(image), axis=2).any():
                raise ValueError(f"Color image for {row.sample_id}")
            solid = np.rot90(np.array(image.convert("L")) >= 150, -1)
    if solid.shape != (128, 128):
        raise ValueError(solid.shape)
    d4 = min(
        hashlib.sha256(m.tobytes()).hexdigest()
        for n in range(4)
        for m in (np.rot90(solid, n), np.rot90(solid, n).T)
    )
    clearance = native_descriptors(solid)["clearance_px"]
    case = SimpleNamespace(solid=solid, meta={"widest_path_clearance_px": clearance})
    features = five_features(case, SimpleNamespace(core=slice(None), height=128))
    return dict(d4=d4, **dict(zip(NAMES, features))), solid


def assign_splits(df, edges):
    """Link shared release ordinals and near-equivalent D4 images before allocation."""
    syn = df[df.role.eq("synthetic")]
    ordinal = (
        syn.sample_id.str.rsplit("/", n=1).str[-1].map(lambda s: int(Path(s).stem))
    )
    links = {n: n for n in ordinal.unique()}

    def root(n):
        while links[n] != n:
            links[n] = links[links[n]]
            n = links[n]
        return n

    for indices in syn.groupby("d4").groups.values():
        values = sorted(set(ordinal.loc[indices]))
        for n in values[1:]:
            a, b = root(n), root(values[0])
            links[max(a, b)] = min(a, b)
    external_neighbours = set()
    for i, j in edges:
        if i in ordinal and j in ordinal:
            a, b = root(ordinal[i]), root(ordinal[j])
            links[max(a, b)] = min(a, b)
        elif i in ordinal or j in ordinal:
            external_neighbours.add(i if i in ordinal else j)
    components = ordinal.map(root)
    groups = np.random.default_rng(42).permutation(sorted(set(components)))
    train_stop, dev_stop = int(0.70 * len(groups)), int(0.85 * len(groups))
    split = {
        g: ("train" if i < train_stop else "dev" if i < dev_stop else "internal")
        for i, g in enumerate(groups)
    }
    df["split"] = df.role
    df["group"] = df.parent_id
    df.loc[syn.index, "group"] = components.map(lambda n: f"ordinal-{n:05d}")
    df.loc[syn.index, "split"] = components.map(split)
    external = df[~df.role.eq("synthetic")]
    affected = components[
        syn.d4.isin(external.d4) | syn.index.isin(external_neighbours)
    ].unique()
    df.loc[components.index[components.isin(affected)], "split"] = (
        "external_overlap_excluded"
    )
    # All relatives of the known development slices retain a visible parent identity.
    seen_d4 = set(external.loc[external.role.eq("external_dev"), "d4"])
    df.loc[df.role.eq("external") & df.d4.isin(seen_d4), "split"] = "external_dev"
    return df


def metrics(rows):
    y = rows.published_k.to_numpy()
    pred = rows.predicted_k.to_numpy()
    error = np.abs(y - pred)
    valid = pred > 0
    return {
        "n": len(y),
        "mae": error.mean(),
        "median_ae": np.median(error),
        "p90_ae": np.quantile(error, 0.9),
        "mape_pct": (100 * error / y).mean(),
        "r2": r2_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "min_reference": y.min(),
        "nonpositive_predictions": int((~valid).sum()),
        "log_mae_positive": np.mean(np.abs(np.log(y[valid]) - np.log(pred[valid])))
        if valid.any()
        else np.nan,
    }


def summarize(predictions, path):
    keys = ["cohort", "experiment", "model", "target_transform", "split"]
    totals = []
    for level in ["all", "family", "folder", "parent_id"]:
        groups = predictions.assign(
            stratum="all" if level == "all" else predictions[level]
        )
        for values, rows in groups.groupby(keys + ["stratum"]):
            if values[-1]:
                totals.append(
                    dict(zip(keys + ["stratum"], values), level=level, **metrics(rows))
                )
    pd.DataFrame(totals).to_csv(path, index=False)


def fit_panel(train, evaluation, cohort, experiment, transform, output):
    from joblib import dump

    models = [
        (
            "porosity_ridge",
            NAMES[:1],
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        ),
        ("geometry_ridge", NAMES, make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        (
            "lightgbm",
            NAMES,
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
            ),
        ),
    ]
    predictions, costs = [], []
    for name, columns, model in models:
        y = train.published_k.to_numpy()
        start = perf_counter()
        model.fit(train[columns], np.log(y) if transform == "log" else y)
        training_time = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(evaluation[columns])
        if transform == "log":
            predicted = np.exp(predicted)
        prediction_time = perf_counter() - start
        label = f"{cohort}_{experiment}_{name}_{transform}"
        artifact = output / "fits" / f"{label}.joblib"
        dump(model, artifact, compress=3)
        costs.append(
            {
                "fit": label,
                "train_n": len(train),
                "eval_n": len(evaluation),
                "training_s": training_time,
                "batch_inference_s": prediction_time,
                "model_bytes": artifact.stat().st_size,
            }
        )
        result = evaluation[
            [
                "sample_id",
                "family",
                "folder",
                "parent_id",
                "group",
                "split",
                "tier",
                "published_k",
            ]
        ].copy()
        result = result.assign(
            cohort=cohort,
            experiment=experiment,
            model=name,
            target_transform=transform,
            predicted_k=predicted,
        )
        predictions.append(result)
    return predictions, costs


def geometry_partition(manifest):
    keys = ["sample_id", "geometry_sha256", "folder", "family", "parent_id", "role"]
    identity_hash = hashlib.sha256(
        manifest[keys].to_csv(index=False, lineterminator="\n").encode()
    )
    corrections = None
    if "pil_to_stb_changed_pixels" in manifest:
        from dual_b_pixels import load_corrections

        changes = META / "dual_b_pixel_corrections.csv"
        corrections = load_corrections(changes)
        identity_hash.update(changes.read_bytes())
    identity = identity_hash.hexdigest()
    path = REPORT / "geometry_partition.csv"
    receipt = REPORT / "geometry_partition.json"
    if receipt.exists() and path.exists():
        info = json.loads(receipt.read_bytes())
        if (
            identity == info["identity"]
            and hashlib.sha256(path.read_bytes()).hexdigest() == info["csv_sha256"]
            and hashlib.sha256((REPORT / "near_pairs.csv").read_bytes()).hexdigest()
            == info["pairs_sha256"]
        ):
            table = pd.read_csv(
                path, keep_default_na=False, float_precision="round_trip"
            )
            return manifest.merge(table, on="sample_id", validate="1:1"), info
    features, masks = [], []
    start = perf_counter()
    for row in manifest.itertuples(index=False):
        features_i, mask = extract_geometry(row, corrections)
        features.append(dict(sample_id=row.sample_id, **features_i))
        masks.append(mask)
    feature_time = perf_counter() - start
    df = manifest.merge(
        pd.DataFrame(features), how="left", on="sample_id", validate="1:1"
    )
    start = perf_counter()
    edges = near_pairs(masks, df.role.eq("synthetic").to_numpy(dtype=bool))
    near_time = perf_counter() - start
    pair_table = [
        dict(left=df.at[i, "sample_id"], right=df.at[j, "sample_id"], **values)
        for (i, j), values in edges.items()
    ]
    pd.DataFrame(
        pair_table, columns=["left", "right", "min_iou", "rotations", "reflected"]
    ).to_csv(REPORT / "near_pairs.csv", index=False)
    df = assign_splits(df, edges)
    df[["sample_id", "group", "split", "d4", *NAMES]].to_csv(
        path, index=False, lineterminator="\n"
    )
    info = {
        "identity": identity,
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pairs_sha256": hashlib.sha256(
            (REPORT / "near_pairs.csv").read_bytes()
        ).hexdigest(),
        "feature_wall_s": feature_time,
        "near_search_wall_s": near_time,
    }
    receipt.write_text(json.dumps(info, indent=2))
    return df, info


def run(args):
    manifest = pd.read_csv(args.manifest, sep="\t", dtype=str, keep_default_na=False)
    if manifest.sample_id.duplicated().any() or not set(manifest.role) <= {
        "synthetic",
        "external",
        "external_dev",
    }:
        raise ValueError("Ambiguous sample identity or role")
    REPORT.mkdir(parents=True, exist_ok=True)
    df, geometry_info = geometry_partition(manifest)
    if args.geometry_only:
        return
    output = REPORT if args.target == "raw" else REPORT / "log_target"
    (output / "fits").mkdir(parents=True, exist_ok=True)
    df.tier = pd.to_numeric(df.tier, errors="raise")
    df.published_k = pd.to_numeric(df.published_k, errors="coerce")
    df["eligible"] = (
        df.published_k.gt(0)
        & np.isfinite(df.published_k)
        & df.d4.notna()
        & df.tier.isin([1, 2])
    )
    df[
        [
            "sample_id",
            "group",
            "d4",
            "family",
            "folder",
            "role",
            "split",
            "tier",
            "eligible",
            *NAMES,
        ]
    ].to_csv(output / "split_features.csv", index=False)
    preds, costs = [], []
    for cohort, tiers in [("verified", [1]), ("published_sensitivity", [1, 2])]:
        eligible = df[df.eligible & df.tier.isin(tiers)]
        training = eligible[eligible.split.eq("train")]
        if len(training) < 2:
            continue
        eval_rows = eligible[
            eligible.split.isin(["dev", "internal", "external", "external_dev"])
        ]
        if cohort == "published_sensitivity":
            # Report agreement with identifiable published external K even if its run
            # missed continuity. These rows never enter an eligible evaluation pool.
            diagnostic = df[
                df.split.isin(["external", "external_dev"])
                & df.tier.eq(3)
                & df.reason.eq("documented_continuity_tolerance_failed")
                & np.isfinite(df.published_k)
                & df.published_k.gt(0)
            ].copy()
            diagnostic["split"] = diagnostic.split + "_failed_continuity"
            eval_rows = pd.concat([eval_rows, diagnostic], ignore_index=True)
        panels = [("group_holdout", training, eval_rows)]
        internal = eligible[eligible.split.eq("internal")]
        for family in FAMILIES:
            panels.append(
                (
                    f"unseen_{family}",
                    training[training.family.ne(family)],
                    internal[internal.family.eq(family)],
                )
            )
        new_folders = {f + "5" for f in FAMILIES}
        panels.append(
            (
                "unseen_folder5",
                training[~training.folder.isin(new_folders)],
                internal[internal.folder.isin(new_folders)],
            )
        )
        for experiment, tr, ev in panels:
            if len(tr) < 2 or ev.empty:
                continue
            if set(tr.d4) & set(ev.d4) or set(tr.group) & set(ev.group):
                raise ValueError(f"Group leakage in {experiment}")
            records, times = fit_panel(tr, ev, cohort, experiment, args.target, output)
            preds.extend(records)
            costs.extend(times)
    if preds:
        predictions = pd.concat(preds, ignore_index=True)
        predictions.to_csv(
            output / "predictions.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        summarize(predictions, output / "metrics.csv")
    pd.DataFrame(costs).to_csv(output / "costs.csv", index=False)
    (output / "run.json").write_text(
        json.dumps(
            {
                "manifest_sha256": hashlib.sha256(
                    args.manifest.read_bytes()
                ).hexdigest(),
                "feature_wall_s": geometry_info["feature_wall_s"],
                "near_search_wall_s": geometry_info["near_search_wall_s"],
                "rows": len(df),
                "eligible": int(df.eligible.sum()),
                "seed": 42,
                "split_unit": "release ordinal connected by D4 native pore and solid IoU >= 0.95",
                "target": args.target,
                "split_counts": df.groupby("split").size().to_dict(),
                "quality_counts": df.groupby("tier").size().to_dict(),
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=META / "dual_b_rows_stb.tsv")
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Freeze the geometry partition before label auditing finishes.",
    )
    parser.add_argument(
        "--target",
        choices=["raw", "log"],
        default="raw",
        help="Use log only with evidence for a common K convention.",
    )
    parser.add_argument(
        "--score-neural",
        type=Path,
        help="Score a completed scheduled worker output directory.",
    )
    args = parser.parse_args()
    if args.manifest.name == "dual_b_rows_stb.tsv":
        REPORT = REPORT / "final_stb"
    with threadpool_limits(limits=1):
        if args.score_neural:
            path = args.score_neural
            predicted = pd.read_csv(path / "predictions.csv")
            parents = pd.read_csv(args.manifest, sep="\t", keep_default_na=False)[
                ["sample_id", "parent_id"]
            ]
            predicted = predicted.merge(parents, on="sample_id", validate="1:1").assign(
                cohort=path.parent.name,
                model=path.name,
                experiment="group_holdout",
                target_transform="raw",
            )
            summarize(predicted, path / "metrics.csv")
        else:
            run(args)
