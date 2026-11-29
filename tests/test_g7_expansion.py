"""Durable publication of successive pre-registered geometry-only training prefixes."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from g7_expansion import activate, expanded_document, version_path


def test_prefix_promotion_and_idempotent_recovery(tmp_path):
    current = tmp_path / "g7_split_expanded.json"
    lock = tmp_path / "activation.lock"
    activate(24, current, lock)
    first = version_path(current, 24)
    earlier = first.read_bytes()
    assert earlier == current.read_bytes()

    # Recover if interrupted after immutable publication and before alias promotion.
    last = version_path(current, 100)
    future = json.dumps(expanded_document(100), indent=2, allow_nan=False) + "\n"
    last.write_bytes(future.encode("utf8"))
    activate(100, current, lock)
    activate(100, current, lock)
    full = json.loads(current.read_bytes())
    early = json.loads(first.read_bytes())
    assert current.read_bytes() == last.read_bytes()
    assert first.read_bytes() == earlier
    assert [r["id"] for r in full["rows"][: len(early["rows"])]] == [
        r["id"] for r in early["rows"]
    ]
    assert [r for r in full["rows"] if r["split"] != "train"] == [
        r for r in early["rows"] if r["split"] != "train"
    ]
    assert early["training_groups"] == full["training_groups"] == 121
    assert (early["by_role"]["train"], full["by_role"]["train"]) == (121, 197)
    weight = defaultdict(float)
    for row in full["rows"]:
        if row["split"] == "train":
            weight[row["group_id"]] += row["group_weight"]
    assert set(weight.values()) == {1}
    with pytest.raises(ValueError, match="regress"):
        activate(24, current, lock)
    assert current.read_bytes() == last.read_bytes()


def test_legacy_snapshot_and_tampered_versions(tmp_path):
    current = tmp_path / "g7_split_expanded.json"
    lock = tmp_path / "activation.lock"
    legacy = (
        (json.dumps(expanded_document(24), indent=2, allow_nan=False) + "\n")
        .replace("\n", "\r\n")
        .encode()
    )
    current.write_bytes(legacy)
    last = version_path(current, 100)
    last.write_bytes(b"{}")
    with pytest.raises(ValueError, match="immutable"):
        activate(100, current, lock)
    assert version_path(current, 24).read_bytes() == current.read_bytes() == legacy
    assert last.read_bytes() == b"{}"
    changed = json.loads(legacy)
    changed["rows"][0]["split"] = "test_id"
    current.write_text(json.dumps(changed), encoding="utf8")
    with pytest.raises(ValueError, match="reservation"):
        activate(100, current, lock)
    assert json.loads(current.read_bytes()) == changed
