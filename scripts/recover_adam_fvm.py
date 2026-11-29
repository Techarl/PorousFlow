"""Restore and verify the frozen Adam v2 FVM pilot directly from release file IDs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
SELECTION = META / "adam_v2_selection.json"
INVENTORY = META / "adam_v2_file_inventory.tsv"
INDEX = META / "adam_fvm_reference_v1.json"
RAW = Path("artifacts/adam_fvm_reference_v1/raw")
CARBON = "rec_729_Permeability"
SUMMARIES = {"Half1": "Half1_GPU_Batch.csv", "Half2": "Half2_GPU_Batch.csv", CARBON: "rec729_GPU_Batch.csv"}
SUPPORT = ["input.txt", "Perm2D.cu", "Perm2D.cuh", "stb_image.h", "cudaJob.sb",
           "TestCUDA.42501559.exp-10-59.out", "a.out"]
URL = "https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/{}/file_downloaded"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    # Ignore platform-specific checkout line endings in tracked text files.
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def plan():
    with INVENTORY.open(encoding="utf-8", newline="") as handle:
        entries = list(csv.DictReader(handle, delimiter="\t"))
    catalog = {(r["folder"], r["filename"]): r for r in entries}
    if len(catalog) != len(entries):
        raise ValueError("Duplicate folder/filename in frozen inventory")
    selection = json.loads(SELECTION.read_bytes())
    pilot = json.loads((ROOT / "reports/adam_pilot_rows.json").read_bytes())
    prior = {r["original_sample_id"]: r for r in pilot["samples"]}
    refs = {}

    def ref(folder, name, base=RAW):
        row = catalog[folder, name]
        path = (base / folder / name).as_posix()
        if path not in refs:
            refs[path] = dict(path=path, file_id=row["file_id"], bytes=int(row["bytes"]),
                              sha256=row["sha256"], url=URL.format(row["file_id"]))
        return refs[path]

    support = {name: ref(CARBON, name) for name in SUPPORT}
    samples = []
    for item in selection["selection"]:
        folder, name = item["folder"], item["filename"]
        sample_id = f"{folder}/{name}"
        row = prior[sample_id]
        stem = Path(name).stem
        geometry = ref(folder, name, Path("artifacts/adam-v2/original"))
        if (item["file_id"], item["sha256"], item["size"], item["url"]) != (
                geometry["file_id"], geometry["sha256"], geometry["bytes"], geometry["url"]):
            raise ValueError(f"Frozen JPEG disagreement for {sample_id}")
        if row["parent_id"] != item["parent_id"] or row["sha256"] != geometry["sha256"]:
            raise ValueError(f"Pilot lineage disagreement for {sample_id}")
        samples.append(dict(sample_id=sample_id, folder=folder, stem=stem, parent_id=item["parent_id"],
                            h5_row=row["h5_row"], geometry=geometry, puv=ref(folder, f"PUV_{stem}.csv"),
                            convergence=ref(folder, f"ConvData_{stem}.csv"), summary=ref(folder, SUMMARIES[folder]),
                            input=support["input.txt"] if folder == CARBON else None,
                            solver_source=support["Perm2D.cuh"] if folder == CARBON else None))
    if len(samples) != 16 or len(set(s["sample_id"] for s in samples)) != 16:
        raise ValueError("Expected 16 unique frozen pilot IDs")
    folder_counts = dict(Counter(r["folder"] for r in entries))
    return refs, dict(dataset_id="adam_fvm_reference_v1", source=selection["dataset"], version=2,
                      license=selection["license"], role="development_pilot",
                      group_fields=["source", "parent_id"], join_key=["folder", "stem"],
                      selection_path=SELECTION.relative_to(ROOT).as_posix(), selection_normalized_sha256=fingerprint(SELECTION),
                      inventory_path=INVENTORY.relative_to(ROOT).as_posix(), inventory_normalized_sha256=fingerprint(INVENTORY),
                      inventory_file_counts=folder_counts, carbon_folder_support=support, samples=samples)


def restore(ref, fetch):
    path = ROOT / ref["path"]

    def verify(data):
        if len(data) != ref["bytes"] or sha(data) != ref["sha256"]:
            raise ValueError(f"Length or SHA-256 mismatch: {ref['path']}")

    if path.exists():
        verify(path.read_bytes())
        return ("cached", ref["bytes"], 0)
    # Three carbon method files were retained in the Sprint 4 intake.
    old = ROOT / "artifacts/adam-v2/record-method" / path.name
    if old.is_file() and path.parent.name == CARBON:
        data, mode, retries = old.read_bytes(), "copied", 0
        verify(data)
    elif fetch:
        for retries in range(3):
            try:
                with requests.get(ref["url"], timeout=(15, 75)) as response:
                    response.raise_for_status()
                    data = response.content
                verify(data)
                break
            except requests.RequestException:
                if retries == 2:
                    raise
                time.sleep(2 ** retries)
        mode = "downloaded"
    else:
        raise FileNotFoundError(f"{path}: use --fetch to restore missing publisher bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return (mode, len(data), retries)


def join_summaries(index):
    summaries = {}
    for folder, filename in SUMMARIES.items():
        with (ROOT / RAW / folder / filename).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            records = {}
            for row in reader:
                number = int(row["imgNum"])
                if number in records:
                    raise ValueError(f"Ambiguous imgNum {number} in {folder}/{filename}")
                records[number] = (reader.line_num, row)
        summaries[folder] = records
    for sample in index["samples"]:
        line, record = summaries[sample["folder"]][int(sample["stem"])]
        sample.update(summary_csv_line_1based=line, summary_record_verbatim=record)
    index["summary_rows_per_folder"] = {f: len(rows) for f, rows in summaries.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true", help="Retrieve missing artifacts using release URLs")
    args = cli.parse_args()
    refs, index = plan()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool:
        actions = list(pool.map(lambda r: restore(r, args.fetch), refs.values()))
    join_summaries(index)
    counts, sizes = Counter(), Counter()
    for mode, size, _ in actions:
        counts[mode] += 1
        sizes[mode] += size
    run = dict(files=dict(counts), payload_bytes=dict(sizes), http_retries=sum(r for _, _, r in actions),
               wall_seconds=round(time.monotonic() - started, 3))
    print(json.dumps(run))
    log = ROOT / RAW.parent / "retrieval_runs.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(run) + "\n")
    if INDEX.exists():
        if json.loads(INDEX.read_bytes()) != index:
            raise ValueError(f"Existing tracked index differs: {INDEX}")
    else:
        INDEX.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
