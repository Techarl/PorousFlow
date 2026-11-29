"""Check the locked statistical units from portable metadata without loading solver labels."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"


def test_locked_ordinal_parent_and_image_identity():
    manifest = json.loads((META / "g6_split.json").read_bytes())
    refs = {r["id"] for r in json.loads((META/"g6_reference_geometries.json").read_bytes())["rows"]}
    rows = manifest["rows"]
    assert not refs.intersection(r["id"] for r in rows)
    assert len({r["mask_sha256"] for r in rows}) == len(rows)
    occupants = defaultdict(set)
    for row in rows:
        occupants[row["parent_id"] or row["release_stem"]].add(row["split"])
    assert sum(bool(v) for v in occupants.values()) == 203
    assert all(len(splits) == 1 for splits in occupants.values())


def test_family_and_porosity_conditions_for_frozen_pairs_and_extrapolation():
    manifest = json.loads((META / "g6_split.json").read_bytes())
    rows = {r["id"]:r for r in manifest["rows"]}
    train = [r for r in rows.values() if r["split"]=="train"]
    trained = {r["family"] for r in train}
    train_phi = [r["porosity"] for r in train]
    assert trained == {"QSGS", "RSPM"}
    assert len(manifest["pairs"]) == 35
    for p in manifest["pairs"]:
        a,b = rows[p["id"]],rows[p["family"]]
        assert a["split"]=="test_id" and a["family"] in trained
        assert b["split"]=="test_family" and b["family"] not in trained
        assert abs(a["porosity"]-b["porosity"])<=.025
        assert all(min(abs(v["porosity"]-phi) for phi in train_phi)<=.025 for v in (a,b))
    for r in rows.values():
        if r["split"]=="test_porosity":
            assert r["family"] in trained and r["porosity"]>max(train_phi)
