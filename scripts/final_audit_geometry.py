"""Reconstruct group identities from source HDF5/JPEG bytes without fitting a model."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from audit import fingerprint, invariant_hash
from dual_a_near import find_pairs
from dual_b_near import near_pairs
from dual_b_pixels import TABLE, load_corrections, solid_mask
from scipy.cluster.hierarchy import DisjointSet

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final_audit"
META = ROOT / "data/metadata"


def require(cond, message):
    if not cond:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


HISTORICAL_MANIFESTS = {
    "g7_expanded": ("g7_split_expanded_024",),
    "g6_g7_allocations": (
        "g6_split",
        "g7_split",
        "g7_split_expanded",
        "g7_split_expanded_024",
    ),
    "g6_g7_geometry_candidates": (
        "g6_candidates",
        "g6_extra_candidates",
        "g7_geometry",
        "g7_extra_geometry",
        "g7_expansion_geometry",
    ),
}


def historical_coverage(df):
    """Keep geometry scanning, split allocation and numerical labels distinct."""
    id_columns = [
        "sample_id",
        "role",
        "tier",
        "eligible",
        "group",
        "split",
        "geometry_sha256",
    ]
    flags = df[id_columns].copy()
    summary = []
    for name, manifests in HISTORICAL_MANIFESTS.items():
        hashes = set()
        for stem in manifests:
            previous = json.loads((META / (stem + ".json")).read_bytes())["rows"]
            hashes.update(
                r.get("jpeg_sha256", r.get("source_sha256")) for r in previous
            )
        exact = df.geometry_sha256.isin(hashes)
        require(len(hashes) == int(exact.sum()), name + " identity mismatch")
        flags[name + "_image"] = exact
        ordinals = set(df.loc[exact & df.role.eq("synthetic"), "group"])
        flags[name + "_synthetic_group"] = df.role.eq("synthetic") & df.group.isin(
            ordinals
        )
        for (split, eligible), rows in flags.groupby(["split", "eligible"]):
            confined = rows.loc[rows[name + "_synthetic_group"]]
            summary.append(
                {
                    "manifests": name,
                    "split": split,
                    "eligible": bool(eligible),
                    "rows": len(rows),
                    "matched_jpegs": int(rows[name + "_image"].sum()),
                    "rows_in_previously_registered_ordinal": len(confined),
                    "previously_registered_ordinals": confined.group.nunique(),
                }
            )
    flags.to_csv(
        OUT / "historical_geometry_coverage.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(summary).to_csv(OUT / "historical_group_coverage.csv", index=False)


def geometry(pressure_data):
    manifest = pd.read_csv(
        ROOT / "reports/dual_a_cpu/manifest.csv", keep_default_na=False
    )
    records = manifest.to_dict("records")
    sources = json.loads((META / "mendeley-v2.json").read_bytes())
    for name, part in manifest.groupby("file"):
        path = pressure_data / name
        require(
            sha(path) == next(s["sha256"] for s in sources if s["filename"] == name),
            name,
        )
        with h5py.File(path) as h:
            require(len(h["name"]) == len(part), f"Unaccounted rows {name}")
            for r in part.itertuples():
                fill = h["input/fill"][r.row, 0]
                core = fill[32:288]
                sim = h["name"].asstr()[r.row]
                identities = (
                    sim,
                    int(sim.split("_")[2]),
                    fingerprint(fill),
                    invariant_hash(fill),
                    invariant_hash(core),
                    invariant_hash(core >= 0.5),
                )
                require(
                    identities
                    == (
                        r.simulation,
                        r.id,
                        r.exact,
                        r.d4_full,
                        r.d4_core,
                        r.d4_core_threshold,
                    ),
                    f"{name}/{r.row}",
                )
    near_a = find_pairs(pressure_data, records)
    sets = DisjointSet(range(len(manifest)))
    for k in ("simulation", "id", "exact", "d4_full", "d4_core", "d4_core_threshold"):
        for indices in manifest.groupby(k).groups.values():
            for i in indices[1:]:
                sets.merge(indices[0], i)
    for pair in near_a["pairs_passing"]:
        sets.merge(pair["left_index"], pair["right_index"])
    for ix in sets.subsets():
        rows = manifest.loc[list(ix)]
        require(
            rows.group.eq(rows.d4_core.min()).all() and rows.group_split.nunique() == 1,
            f"A relatives in different groups {list(ix)}",
        )
    a_summary = {}
    for column in ("split", "group_split"):
        a_summary[column] = {
            k: {"rows": len(g), "groups": g.group.nunique()}
            for k, g in manifest.groupby(column)
        }

    audit = pd.read_csv(META / "dual_b_rows_stb.tsv", sep="\t", keep_default_na=False)
    part = pd.read_csv(
        ROOT / "reports/dual_b_models/final_stb/split_features.csv",
        keep_default_na=False,
    )
    df = audit.merge(
        part[["sample_id", "split", "group", "eligible", "d4"]],
        on="sample_id",
        validate="one_to_one",
    )
    require(len(df) == 5200 and df.sample_id.is_unique, "Invalid B manifest join")
    corrections = load_corrections(TABLE)
    masks = []
    for r in df.itertuples(index=False):
        raw = (ROOT / r.geometry_path).read_bytes()
        img = np.rot90(solid_mask(raw, r, corrections), -1)
        digest = min(
            hashlib.sha256(t.tobytes()).hexdigest()
            for k in range(4)
            for t in (np.rot90(img, k), np.rot90(img, k).T)
        )
        require(digest == r.d4, f"B image D4 mismatch {r.sample_id}")
        masks.append(img)
    # Passing all-true compares every pair, including external/external.
    b_edges = near_pairs(masks, np.ones(len(df), dtype=bool))
    pairs = []
    for (i, j), values in b_edges.items():
        l, r = df.iloc[i], df.iloc[j]
        pairs.append(
            {
                "left": l.sample_id,
                "right": r.sample_id,
                "left_role": l.role,
                "right_role": r.role,
                "left_parent": l.parent_id,
                "right_parent": r.parent_id,
                "min_iou": values["min_iou"],
                "rotations": values["rotations"],
                "reflected": values["reflected"],
            }
        )
    require(
        all(
            e["left_role"] != "synthetic" and e["right_role"] != "synthetic"
            for e in pairs
        ),
        "Previously unreported synthetic near pair",
    )
    pd.DataFrame(
        pairs,
        columns=[
            "left",
            "right",
            "left_role",
            "right_role",
            "left_parent",
            "right_parent",
            "min_iou",
            "rotations",
            "reflected",
        ],
    ).to_csv(OUT / "b_near_pairs.csv", index=False)
    external = df[df.role != "synthetic"]
    syn = df[df.role == "synthetic"]
    require(
        (syn.groupby("group").split.nunique() == 1).all()
        and (syn.groupby("d4").split.nunique() == 1).all(),
        "B split leak",
    )
    ordinals = syn.release_stem.astype(int)
    require(
        syn.group.eq(ordinals.map(lambda n: f"ordinal-{n:05d}")).all(),
        "Unexpected ordinal grouping",
    )
    shuffle = np.random.default_rng(42).permutation(sorted(ordinals.unique()))
    split_by_ordinal = {
        g: ("train" if i < 210 else "dev" if i < 255 else "internal")
        for i, g in enumerate(shuffle)
    }
    require(
        syn.split.eq(ordinals.map(split_by_ordinal)).all(),
        "Seed 42 ordinal assignment differs",
    )
    require(
        set(syn.d4).isdisjoint(external.d4)
        and set(syn.geometry_sha256).isdisjoint(external.geometry_sha256),
        "B split overlap",
    )
    pilot = json.loads((META / "adam_v2_selection.json").read_bytes())["selection"]
    require(
        {s["sha256"] for s in pilot}
        == set(external.loc[external.role == "external_dev", "geometry_sha256"]),
        "16-slice pilot discrepancy",
    )
    g7 = pd.DataFrame(
        json.loads((META / "g7_split_expanded_024.json").read_bytes())["rows"]
    )
    touch = (
        g7[["jpeg_sha256", "split"]]
        .rename(columns={"split": "g7_role"})
        .merge(
            df[["geometry_sha256", "sample_id", "role", "split"]],
            left_on="jpeg_sha256",
            right_on="geometry_sha256",
            validate="1:1",
        )
    )
    require(len(touch) == len(g7), "G7 SHA join incomplete")
    touch.to_csv(OUT / "historical_g7_overlap.csv", index=False)
    historical_coverage(df)
    exclude = df[(df.tier == 3)][
        ["sample_id", "family", "parent_id", "role", "split", "tier", "reason"]
    ]
    exclude.to_csv(OUT / "b_tier3.csv", index=False)
    pairs_with_pilot = [
        e
        for e in pairs
        if {e["left_role"], e["right_role"]} == {"external_dev", "external"}
    ]
    related_new = {
        e["left"] if e["left_role"] == "external" else e["right"]
        for e in pairs_with_pilot
    }
    return {
        "pressure": {
            "splits": a_summary,
            "rows": len(manifest),
            "near_pairs": len(near_a["pairs_passing"]),
            "distinct_train_grids": manifest.loc[
                manifest.split == "train", "exact"
            ].nunique(),
            "cross_role_pairs": 0,
        },
        "permeability": {
            "rows": len(df),
            "n_D4_pairs": len(df) * (len(df) - 1) // 2,
            "synthetic_involved_near_pairs": 0,
            "external_near_pairs": len(pairs),
            "exact_external_distinct": external.d4.nunique(),
            "external_pairs_involving_prior_dev": len(pairs_with_pilot),
            "distinct_other_slices_near_pilot": len(related_new),
            "pairs_between_specimens": sum(
                e["left_parent"] != e["right_parent"] for e in pairs
            ),
            "tier_by_family": df.groupby(["family", "tier"])
            .size()
            .rename("rows")
            .reset_index()
            .to_dict("records"),
            "split_tier": df.groupby(["split", "tier", "eligible"])
            .size()
            .rename("rows")
            .reset_index()
            .to_dict("records"),
            "synthetic_exclusions": exclude.loc[exclude.role == "synthetic"].to_dict(
                "records"
            ),
            "exact_prior_external": 16,
            "distinct_external_parents": external.parent_id.nunique(),
            "historical_overlap": touch.groupby(["g7_role", "split"])
            .size()
            .rename("rows")
            .reset_index()
            .to_dict("records"),
        },
    }
