"""Replay the Adam v2 join/numerics and historical FNO checksums from local bytes."""

import hashlib
import json
from pathlib import Path

import audit_adam_fvm as native
import recover_adam_fvm as archive

ROOT = Path(__file__).resolve().parents[1]


def verify_file(path, expected_size, expected_hash):
    path = ROOT / path
    if path.stat().st_size != expected_size:
        raise ValueError(f"Unexpected size: {path}")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected_hash:
        raise ValueError(f"Digest differs: {path}")
    return actual


def main():
    refs, index = archive.plan()
    for r in refs.values():
        verify_file(r["path"], r["bytes"], r["sha256"])
    archive.join_summaries(index)
    if index != json.loads(archive.INDEX.read_bytes()):
        raise ValueError("Rebuilt Adam index differs")
    samples = [native.audit(s) for s in index["samples"]]
    if samples != json.loads(native.RESULT.read_bytes())["samples"]:
        raise ValueError("Recomputed native per-sample diagnostics differ")
    weights = {}
    for p in sorted((ROOT / "data/metadata/s4_models").glob("*.json")):
        m = json.loads(p.read_bytes())
        digest = verify_file(
            m["weights_path"], m["checkpoint_bytes"], m["weights_sha256"]
        )
        weights[m["artifact_id"]] = {"sha256": digest, "bytes": m["checkpoint_bytes"]}
    if set(weights) != {
        f"{arm}-{seed}" for arm in ("standard", "compact") for seed in (42, 43, 44)
    }:
        raise ValueError("Incomplete historical checkpoint panel")
    metadata = [
        {
            "sample": s["sample_id"],
            "summary_line": r["summary_line"],
            "input_deck": s["input"]["file_id"] if s["input"] else None,
            "iterations": r["convergence"]["iterations"],
            "residual": r["convergence"]["final_R"],
            "K_released": r["convergence"]["final_K"],
            "termination_evidence": r["convergence"]["termination_evidence"],
        }
        for s, r in zip(index["samples"], samples, strict=True)
    ]
    report = {
        "scope": "offline Adam native release, frozen development pilot, six historical FNO binaries",
        "command": "python scripts/g6_verify_historical.py",
        "source_doi": index["source"],
        "source_index": "data/metadata/adam_fvm_reference_v1.json",
        "verified_native_unique_files": len(refs),
        "verified_native_bytes": sum(r["bytes"] for r in refs.values()),
        "unique_images": len(metadata),
        "unique_puv": len({s["puv"]["file_id"] for s in index["samples"]}),
        "unique_histories": len(
            {s["convergence"]["file_id"] for s in index["samples"]}
        ),
        "unique_folder_summaries": len(
            {s["summary"]["file_id"] for s in index["samples"]}
        ),
        "unique_carbon_support_files": len(index["carbon_folder_support"]),
        "recovered_index_and_numerical_rows_identical": True,
        "joined_samples": metadata,
        "historical_checkpoints": weights,
        "verified_checkpoint_bytes": sum(w["bytes"] for w in weights.values()),
    }
    out = ROOT / "reports/g6_historical_verification.json"
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if out.exists() and report != json.loads(out.read_bytes()):
        raise ValueError("Existing report differs from current checks")
    if not out.exists():
        out.write_text(payload, encoding="utf8")
    print(
        len(metadata),
        "joined samples,",
        len(refs),
        "native files,",
        len(weights),
        "checkpoints verified",
    )


if __name__ == "__main__":
    main()
