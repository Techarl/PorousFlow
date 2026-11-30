"""Rescore the frozen final STB Task B predictions without fitting or selecting models."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from dual_b_pixels import load_corrections, solid_mask
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/final_b"
META = ROOT / "data/metadata"
CPU = ROOT / "reports/dual_b_models/final_stb"
GPU = ROOT / "reports/dual_b_neural"
MANIFEST = META / "dual_b_rows_stb.tsv"
CORRECTIONS = META / "dual_b_pixel_corrections.csv"
FEATURES = CPU / "split_features.csv"
BASE = "b91f54f"
PARENTS = {"foam": "aluminum_foam_CT", "carbon": "carbon_electrode_reconstruction"}
FAMILIES = ["QSGS", "RSPM", "Voronoi"]
MODELS = ["porosity_ridge", "geometry_ridge", "lightgbm"]
NEURAL = ["small_cnn", "resnet18", "vgg19_control"]


def input_files():
    files = [MANIFEST, CORRECTIONS, FEATURES, ROOT / "scripts/dual_b_pixels.py"]
    files += [CPU / "predictions.csv.gz", CPU / "log_target/predictions.csv.gz"]
    files += [GPU / m / "scored.csv" for m in NEURAL]
    files += [CPU / "metrics.csv", CPU / "log_target/metrics.csv", GPU / "metrics.csv"]
    relative = [p.relative_to(ROOT).as_posix() for p in files]
    subprocess.run(
        ["git", "diff", "--quiet", BASE, "--", *relative], check=True, cwd=ROOT
    )
    if len(relative) != len(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", BASE, "--", *relative],
            cwd=ROOT,
            text=True,
        ).splitlines()
    ):
        raise ValueError("Missing frozen input")
    return dict(
        zip(relative, [hashlib.sha256(p.read_bytes()).hexdigest() for p in files])
    )


def wrap_y_fraction(components, count, pore_pixels):
    """Merge components meeting at vertically periodic transverse faces."""
    upper, lower = components[0], components[-1]
    shared = (upper != 0) & (lower != 0)
    adjacency = csr_matrix(
        (np.ones(shared.sum(), dtype=np.uint8), (upper[shared], lower[shared])),
        shape=(count + 1, count + 1),
    )
    _, merged = connected_components(adjacency, directed=False)
    through = np.intersect1d(merged[components[:, 0]], merged[components[:, -1]])
    through = through[through != merged[0]]
    return np.isin(merged[components], through).sum() / pore_pixels


def masks_and_topology(manifest, features):
    corrections = load_corrections(CORRECTIONS)
    result = []
    for row in manifest.itertuples():
        pore = ~solid_mask((ROOT / row.geometry_path).read_bytes(), row, corrections)
        components, number = label(pore)
        through = np.intersect1d(components[:, 0], components[:, -1])
        through = through[through != 0]
        through_pixels = np.count_nonzero(np.isin(components, through))
        pore_count = pore.sum()
        # Unweighted edges join face neighbours. A shortest path can begin at any
        # fluid cell on the left and finish at any fluid cell on the right.
        path_ratio = np.nan
        if len(through):
            flat = np.arange(pore.size).reshape(pore.shape)
            horiz = pore[:, 1:] & pore[:, :-1]
            vert = pore[1:] & pore[:-1]
            src = np.concatenate([flat[:, :-1][horiz], flat[:-1][vert]])
            dst = np.concatenate([flat[:, 1:][horiz], flat[1:][vert]])
            adj = csr_matrix(
                (np.ones(len(src), np.uint8), (src, dst)), shape=(pore.size, pore.size)
            )
            dist = dijkstra(
                adj,
                directed=False,
                unweighted=True,
                min_only=True,
                indices=flat[:, 0][pore[:, 0]],
            )
            path_ratio = dist[flat[:, -1][pore[:, -1]]].min() / (pore.shape[1] - 1)
        result.append(
            (
                row.sample_id,
                pore.mean(),
                number,
                len(through),
                through_pixels / pore_count,
                path_ratio,
                wrap_y_fraction(components, number, pore_count),
            )
        )
    geo = pd.DataFrame(
        result,
        columns=[
            "sample_id",
            "image_porosity",
            "components",
            "spanning_components",
            "spanning_pore_fraction",
            "shortest_path_ratio",
            "wrapped_spanning_pore_fraction",
        ],
    )
    comp = geo.merge(
        features[["sample_id", "porosity"]], validate="one_to_one", on="sample_id"
    )
    np.testing.assert_allclose(comp.porosity, comp.image_porosity, rtol=0, atol=1e-12)
    return geo


def load_frozen(meta):
    panels = []
    for target, path in [("raw", CPU), ("log", CPU / "log_target")]:
        pred = pd.read_csv(path / "predictions.csv.gz")
        if (
            set(pred.target_transform) != {target}
            or set(pred.cohort) != {"published_sensitivity"}
            or set(pred.model) != set(MODELS)
        ):
            raise ValueError("Unexpected tabular panel")
        pred["model"] = pred.model + "_" + target
        panels.append(pred)
    for model in NEURAL:
        frame = pd.read_csv(GPU / model / "scored.csv")
        panels.append(frame.assign(model=model + "_raw", experiment="group_holdout"))
    predictions = pd.concat(panels, ignore_index=True)
    joined = predictions.merge(
        meta, on="sample_id", how="left", validate="many_to_one", suffixes=("_pred", "")
    )
    if (
        joined.duplicated(["experiment", "model", "sample_id"]).any()
        or joined.group.isna().any()
    ):
        raise ValueError("Duplicated prediction or unknown ID")
    if not (joined["group_pred"].fillna(joined["group"]) == joined.group).all():
        raise ValueError("Source group identity changed")
    for col in ["family", "folder", "parent_id", "tier", "published_k"]:
        if not joined[col].fillna("").eq(joined[col + "_pred"].fillna("")).all():
            raise ValueError(f"Joined {col} differs from frozen score file")
    if (
        not joined.split_pred.str.replace("_failed_continuity", "", regex=False)
        .eq(joined.split)
        .all()
    ):
        raise ValueError("Split mismatch")
    if (
        not np.isfinite(joined.predicted_k).all()
        or not np.isfinite(joined.published_k).all()
        or joined.published_k.min() <= 0
    ):
        raise ValueError("Invalid values in frozen score panel")
    expected = set(meta.sample_id)
    for _, g in joined[joined.experiment.eq("group_holdout")].groupby("model"):
        if set(g.sample_id) != expected:
            raise ValueError("Non-matching evaluation rows")
    if len(joined[joined.experiment.eq("group_holdout")]) != 9 * 2050:
        raise ValueError("Unexpected score count")
    return joined


def add_errors(data):
    data = data.copy()
    data["signed_error"] = data.predicted_k - data.published_k
    data["abs_error"] = data.signed_error.abs()
    data["ape_pct"] = 100 * data.abs_error / data.published_k
    data["log_ae"] = (
        np.log(data.predicted_k.where(data.predicted_k > 0)) - np.log(data.published_k)
    ).abs()
    return data


def metrics(frame):
    y = frame.published_k.to_numpy()
    error = frame.signed_error.to_numpy()
    ss = np.square(y - y.mean()).sum()
    return {
        "n": len(frame),
        "n_groups": frame.group.nunique(),
        "mae": frame.abs_error.mean(),
        "median_ae": frame.abs_error.median(),
        "rmse": np.sqrt(np.mean(error**2)),
        "bias": error.mean(),
        "mape_pct": frame.ape_pct.mean(),
        "median_ape_pct": frame.ape_pct.median(),
        "p90_ape_pct": frame.ape_pct.quantile(0.9),
        "r2": 1 - (error**2).sum() / ss if len(np.unique(y)) > 1 and ss > 0 else np.nan,
        "log_mae_positive": frame.log_ae.mean(),
        "n_nonpositive": int((frame.predicted_k <= 0).sum()),
        "n_log_valid": int(frame.log_ae.notna().sum()),
        "k_min": y.min(),
        "k_max": y.max(),
    }


def aggregate(data, keys):
    result = []
    for group, sub in data.groupby(keys, sort=True, dropna=False):
        group = group if isinstance(group, tuple) else (group,)
        result.append({**dict(zip(keys, group)), **metrics(sub)})
    return pd.DataFrame(result)


def cohorts(panel):
    masks = {
        "internal": panel.split.eq("internal"),
        "dev": panel.split.eq("dev"),
        "external_all": panel.role.str.startswith("external"),
        "external_unseen": panel.role.eq("external"),
        "external_seen": panel.role.eq("external_dev"),
    }
    for tag, parent in PARENTS.items():
        mask = panel.parent_id.eq(parent)
        masks[tag + "_all"] = mask
        masks[tag + "_unseen"] = mask & panel.role.eq("external")
        masks[tag + "_seen"] = mask & panel.role.eq("external_dev")
    sizes = {
        "dev": 675,
        "internal": 675,
        "external_all": 700,
        "external_unseen": 684,
        "external_seen": 16,
        "foam_all": 400,
        "foam_seen": 8,
        "foam_unseen": 392,
        "carbon_all": 300,
        "carbon_seen": 8,
        "carbon_unseen": 292,
    }
    rows = []
    for cohort, mask in masks.items():
        scoped = panel[mask]
        sizes_by_model = scoped.groupby("model").size()
        if len(sizes_by_model) != 9 or not sizes_by_model.eq(sizes[cohort]).all():
            raise ValueError(f"Incomplete cohort {cohort}")
        rows.append(
            aggregate(scoped, ["model"]).assign(
                cohort=cohort,
                tiers=",".join(str(x) for x in sorted(scoped.tier.unique())),
            )
        )
    table = pd.concat(rows, ignore_index=True)
    for col in ["mape_pct", "mae", "r2"]:
        table[col + "_rank"] = (
            table.groupby("cohort")[col]
            .rank(ascending=col != "r2", method="min")
            .astype(int)
        )
    return table


def verify_historical(comparison):
    """Reconcile disjoint panels with metrics archived for the original fits."""
    split_names = {
        "dev": "dev",
        "internal": "internal",
        "external": "foam_unseen",
        "external_dev": "foam_seen",
        "external_failed_continuity": "carbon_unseen",
        "external_dev_failed_continuity": "carbon_seen",
    }
    old = []
    for path in [CPU, CPU / "log_target"]:
        f = pd.read_csv(path / "metrics.csv")
        f = f[f.experiment.eq("group_holdout") & f.stratum.eq("all")].copy()
        f["model"] = f.model + "_" + f.target_transform
        f["cohort"] = f.split.map(split_names)
        old.append(f)
    f = pd.read_csv(GPU / "metrics.csv")
    f = f[f.dimension.eq("all")].copy()
    f["model"] = f.model + "_raw"
    split = f.split.mask(f.tier.eq(3), f.split + "_failed_continuity")
    f["cohort"] = split.map(split_names)
    old.append(f)
    keys = ["model", "cohort"]
    cols = ["n", "mape_pct", "mae", "r2"]
    matched = pd.concat(old, ignore_index=True)[keys + cols].merge(
        comparison[keys + cols], on=keys, validate="one_to_one"
    )
    if len(matched) != 54:
        raise ValueError("Wrong archive cohort count")
    for col in cols:
        np.testing.assert_allclose(
            matched[col + "_x"], matched[col + "_y"], rtol=1e-7, atol=1e-12
        )
    return len(matched)


def range_diagnostic(panel):
    rows = []
    for parent, family in PARENTS.items():
        external = panel[panel.family.eq(family) & panel.role.eq("external")]
        lower, upper = external.published_k.agg(["min", "max"])
        sample = panel[
            panel.split.eq("internal") & panel.published_k.between(lower, upper)
        ]
        rows.append(
            aggregate(sample, ["model"]).assign(
                reference_parent=parent, reference_k_min=lower, reference_k_max=upper
            )
        )
    return pd.concat(rows, ignore_index=True)


def associations(frame):
    """Describe covariation within specified strata; no P values from correlated slices."""
    strata = {
        "internal_all": frame.split.eq("internal"),
        "foam_unseen": frame.parent_id.eq(PARENTS["foam"]) & frame.role.eq("external"),
        "carbon_unseen": frame.parent_id.eq(PARENTS["carbon"])
        & frame.role.eq("external"),
    }
    for family in FAMILIES:
        strata["internal_" + family] = frame.split.eq("internal") & frame.family.eq(
            family
        )
    rows = []
    for name, mask in strata.items():
        for model, sub in frame[mask].groupby("model"):
            for x in [
                "image_porosity",
                "spanning_pore_fraction",
                "shortest_path_ratio",
                "wrapped_spanning_pore_fraction",
                "components",
                "published_k",
            ]:
                for y in ["ape_pct", "abs_error"]:
                    pair = sub[[x, y]].dropna()
                    rho = (
                        pair[x].corr(pair[y], method="spearman")
                        if pair[x].nunique() > 1 and pair[y].nunique() > 1
                        else np.nan
                    )
                    rows.append(
                        {
                            "cohort": name,
                            "model": model,
                            "x": x,
                            "y": y,
                            "n": len(pair),
                            "n_unique_x": pair[x].nunique(),
                            "x_min": pair[x].min(),
                            "x_median": pair[x].median(),
                            "x_max": pair[x].max(),
                            "spearman_rho": rho,
                        }
                    )
    return pd.DataFrame(rows)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    sources = input_files()
    manifest = pd.read_csv(MANIFEST, sep="\t")
    features = pd.read_csv(FEATURES)
    meta = manifest.merge(
        features[
            ["sample_id", "group", "split", "porosity", "family", "folder", "tier"]
        ],
        on=["sample_id", "family", "folder", "tier"],
        validate="one_to_one",
    )
    if len(meta) != 5200:
        raise ValueError("Incomplete frozen manifest/feature join")
    synthetic = meta[meta.role.eq("synthetic")]
    qualified = synthetic[synthetic.tier.eq(2)]
    split_ids = {name: set(sub.group) for name, sub in qualified.groupby("split")}
    if any(
        split_ids[a] & split_ids[b]
        for a, b in (("train", "dev"), ("dev", "internal"), ("train", "internal"))
    ):
        raise ValueError("Synthetic ordinal group occurs in multiple splits")
    for name, n in (("train", 3147), ("dev", 675), ("internal", 675)):
        if sum(qualified.split == name) != n:
            raise ValueError(f"Unexpected eligible count for {name}")
    if set(meta.loc[meta.role.str.startswith("external"), "split"]) != {
        "external",
        "external_dev",
    }:
        raise ValueError("External row belongs to an internal split")
    if set(synthetic.loc[synthetic.tier.eq(3), "sample_id"]) != {
        "QSGS3/00091",
        "RSPM2/00060",
        "RSPM5/00196",
    }:
        raise ValueError("Unexpected synthetic excluded records")
    meta = meta.loc[
        meta.split.isin(["dev", "internal", "external", "external_dev"])
    ].copy()
    if len(meta) != 2050:
        raise ValueError("Unexpected evaluation split")
    topology = masks_and_topology(meta, features)
    meta = meta.merge(topology, on="sample_id", validate="one_to_one")
    meta["k_exponent"] = np.floor(np.log10(meta.published_k)).astype(int)
    all_pred = add_errors(load_frozen(meta))
    panel = all_pred.loc[all_pred.experiment.eq("group_holdout")].copy()
    internal = panel[panel.split.eq("internal")].copy()
    sizes = cohorts(panel)
    matched_panels = verify_historical(sizes)
    range_diagnostic(panel).to_csv(
        REPORT / "internal_within_external_k_range.csv", index=False
    )
    sizes.to_csv(REPORT / "cohort_metrics.csv", index=False)
    kcross = pd.concat([internal, internal.assign(family="all")], ignore_index=True)
    aggregate(kcross, ["model", "family", "k_exponent"]).to_csv(
        REPORT / "internal_family_k_decade.csv", index=False
    )
    aggregate(
        panel[panel.split.isin(["dev", "internal"])], ["split", "model", "family"]
    ).to_csv(REPORT / "synthetic_family.csv", index=False)
    aggregate(
        panel[panel.role.str.startswith("external")],
        ["model", "role", "split", "family", "parent_id", "tier", "k_exponent"],
    ).to_csv(REPORT / "external_k_decade.csv", index=False)
    aggregate(panel, ["split", "tier", "model", "family", "group"]).to_csv(
        REPORT / "group_family.csv", index=False
    )
    aggregate(panel, ["split", "tier", "model", "group"]).to_csv(
        REPORT / "groups.csv", index=False
    )
    associations(panel).to_csv(REPORT / "error_associations.csv", index=False)
    agg_transfer = aggregate(
        all_pred[~all_pred.experiment.eq("group_holdout")],
        ["experiment", "model", "family"],
    )
    agg_transfer.to_csv(REPORT / "out_of_family_or_folder.csv", index=False)
    keep = [
        "sample_id",
        "split",
        "group",
        "family",
        "parent_id",
        "role",
        "tier",
        "k_exponent",
        "image_porosity",
        "components",
        "spanning_components",
        "spanning_pore_fraction",
        "shortest_path_ratio",
        "wrapped_spanning_pore_fraction",
        "published_k",
    ]
    meta[keep].to_csv(
        REPORT / "eval_geometries.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    panel[
        [
            "model",
            "sample_id",
            "published_k",
            "predicted_k",
            "signed_error",
            "abs_error",
            "ape_pct",
            "log_ae",
        ]
    ].to_csv(
        REPORT / "matched_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    receipt = {
        "git_base": BASE,
        "original_model_cohorts_verified": matched_panels,
        "input_sha256": sources,
        "evaluation_rows": len(meta),
        "group_holdout_predictions": len(panel),
        "transfer_predictions": int((all_pred.experiment != "group_holdout").sum()),
        "evaluations": list(sizes.cohort.unique()),
        "log_error": "natural log, counted only for positive predictions",
        "connectivity": "native y,x, open transverse edges, four face-neighbours, left-right spanning components",
    }
    (REPORT / "verification.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
