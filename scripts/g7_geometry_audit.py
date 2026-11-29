"""Rebuild ancestry, eligibility and shape contrasts without opening any flow labels."""

import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import label

from g6_pool import META, ROOT
from g7_geometry import AUDIT, PANEL
from g7_extend_geometry import EXTRA, SOURCES
from g7_expansion import EXPAND, GEOMETRY, IMAGES
from g7_split import RESERVE, SPLIT


def read(p):
    return json.loads(p.read_bytes())


def spans(pore):
    labels = label(pore)[0]
    return len(set(labels[0]) & set(labels[-1]) - {0})


def verify():
    controls = read(PANEL)["rows"]
    rows = {r["id"]: r for f in (AUDIT, EXTRA, GEOMETRY) for r in read(f)["rows"]}
    published = [
        r
        for f in [
            META / "g6_adam_images.json",
            META / "g6_adam_extra_images.json",
            SOURCES,
            IMAGES,
        ]
        for r in read(f)["rows"]
    ]
    if set(rows) != {r["sample_id"] for r in published}:
        raise ValueError("Manifest membership differs")
    groups = {}
    geometry = defaultdict(Counter)
    for r in published:
        key = r["sample_id"]
        groups[key] = (
            r["parent_id"]
            or f"adam-generation-ordinal-{int(r['filename'].split('.')[0]):05d}"
        )
        if groups[key] != rows[key]["group_id"]:
            raise ValueError("Unexpected group proxy")
        p = (
            ROOT / r["cache_path"]
            if "cache_path" in r
            else ROOT
            / (
                "artifacts/adam-v2/original"
                if r["parent_id"]
                else "artifacts/g6/pool/original"
            )
            / r["folder"]
            / r["filename"]
        )
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("JPEG changed")
        with Image.open(p) as img:
            mask = np.flipud(np.asarray(img.convert("L")) >= 150).T
        stored = ROOT / rows[key]["mask_path"]
        if hashlib.sha256(stored.read_bytes()).hexdigest() != rows[key][
            "mask_sha256"
        ] or not np.array_equal(mask, np.load(stored)):
            raise ValueError("Registered native mask disagrees with source")
        counts = {}
        for n in (32, 64, 128):
            f = 128 // n
            solid = mask.reshape(n, f, n, f).sum((1, 3)) * 2 >= f * f
            counts[n] = spans(~solid)
            stats = rows[key]["metrics"][str(n)]
            if counts[n] != stats["face_spans"] or (~solid).mean() != stats["porosity"]:
                raise ValueError("Spanning or porosity disagreement")
        if "cache_path" not in r:
            table = geometry[r["family"]]
            table.update(n=1, native_spans=int(counts[128] > 0))
            for n in (64, 32):
                table[f"lost_{n}"] += int(counts[128] > 0 and counts[n] == 0)
                table[f"gained_{n}"] += int(counts[128] == 0 and counts[n] > 0)
    old = {k for k, r in rows.items() if r["g6_role"]}
    old_groups = (
        {groups[k] for k in old}
        | set(read(META / "g6_split.json")["reserved_validation_scan_groups"])
        | {r["group_id"] for r in controls}
    )
    split = read(SPLIT)
    panels = read(RESERVE)["panels"]
    enrolled = {r["id"]: r for r in split["rows"]}
    cohorts = {
        name: {k for k, r in enrolled.items() if r["split"] == name}
        for name in split["by_role"]
    }
    by_role = {k: {groups[i] for i in ids} for k, ids in cohorts.items()}
    for a in by_role:
        for b in by_role:
            if a == b or {a, b} == {"test_family", "test_topology"}:
                continue
            if by_role[a] & by_role[b]:
                raise ValueError(f"Leaked ordinal across {a}/{b}")
        if a.startswith("test") and (by_role[a] & old_groups):
            raise ValueError("Previously used confirmation group")
    assert by_role["test_topology"] <= by_role["test_family"]
    primary_sources = {
        r["sample_id"] for f in (SOURCES, IMAGES) for r in read(f)["rows"]
    }
    if any(
        not ids <= primary_sources for k, ids in cohorts.items() if k.startswith("test")
    ):
        raise ValueError("Confirmation includes previously acquired image")
    ext = read(EXPAND)
    ext_unique = {groups[i] for i in ext["independent_first"]}
    ext_sibling = {groups[i] for i in ext["train_siblings"]}
    assert len(ext_unique) == len(
        ext["independent_first"]
    ) and not ext_unique & set.union(*by_role.values())
    assert (
        len(ext_sibling) == len(ext["train_siblings"])
        and ext_sibling <= by_role["train"]
    )
    assert len({r["canonical_d4_sha256"] for r in rows.values()}) == len(rows)
    pairs = [
        (enrolled[i], enrolled[j])
        for i, j in zip(panels["test_id"], panels["test_family"])
        if i in enrolled and j in enrolled
    ]
    diffs = [abs(a["porosity"] - b["porosity"]) for a, b in pairs]
    assert len(pairs) == len(cohorts["test_id"]) == len(cohorts["test_family"])
    phi = lambda ids: [rows[i]["metrics"]["128"]["porosity"] for i in ids]
    assert min(phi(cohorts["train"])) <= min(
        phi(cohorts["test_id"] | cohorts["test_family"])
    )
    assert max(phi(cohorts["train"])) >= max(
        phi(cohorts["test_id"] | cohorts["test_family"])
    )
    assert min(phi(cohorts["test_porosity"])) > max(
        phi(set(ext["independent_first"] + ext["train_siblings"]) | cohorts["train"])
    )
    return dict(
        geometry_files_checked=len(rows),
        original_panel_counts=dict(geometry),
        scanned_parent_proxy_groups=len(set(groups.values())),
        new_jpegs=len(primary_sources),
        newly_enrolled_cases=len(enrolled),
        enrolled_groups=len(set.union(*by_role.values())),
        cohorts={
            k: dict(
                n=len(cohorts[k]),
                n_groups=len(g),
                native_phi_range=[min(phi(cohorts[k])), max(phi(cohorts[k]))],
                native_clearance_range=[
                    min(rows[i]["metrics"]["128"]["clearance_px"] for i in cohorts[k]),
                    max(rows[i]["metrics"]["128"]["clearance_px"] for i in cohorts[k]),
                ],
                native_open_coarse_closed=sum(
                    rows[i]["metrics"]["32"]["face_spans"] == 0 for i in cohorts[k]
                ),
            )
            for k, g in by_role.items()
        },
        cumulative_unique_with_prior=split["cumulative_distinct_geometries"],
        cumulative_unique_with_all_extensions=ext["cumulative_max_distinct"],
        expanded_train_groups=len(ext_unique | by_role["train"]),
        extra_sibling_count=len(ext_sibling),
        matched_pairs=len(pairs),
        mean_abs_porosity_gap=float(np.mean(diffs)),
        max_abs_porosity_gap=max(diffs),
        historical_or_training_groups_in_fresh_confirmation=0,
        topology_groups_shared_with_confirmatory_voronoi=len(by_role["test_topology"]),
        notes="Confirmed novel JPEG and unseen proxy ordinal. Each previously coarse-severed challenge shape shares a proxy ordinal with one Voronoi confirmation case. Material slices stay within development parents.",
    )


if __name__ == "__main__":
    result = verify()
    (ROOT / "reports/g7_geometry_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        result["geometry_files_checked"],
        result["newly_enrolled_cases"],
        result["enrolled_groups"],
        result["historical_or_training_groups_in_fresh_confirmation"],
    )
