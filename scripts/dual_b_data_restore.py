"""Restore the Adam v2 labeled folders by SHA-256 from bounded ZIP range requests.

python scripts/dual_b_data_restore.py --source-root ../repo
Range bodies are cached atomically. Reservations survive interruptions and retries.
"""

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local

import requests

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
CACHE = ROOT / "artifacts/dual_b"
CAT = META / "dual_b_files.tsv"
DATA = CACHE / "raw"
API = "https://data.mendeley.com/public-api/zip/576dvrrsdx/download/2"
SIZE = 1005631116
BLOCK = 2**21
LIMIT = 2110792206  # shared remaining bytes after reserving 8 MiB for the parent job
LOCK = Lock()
TLS = local()


def write_tsv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(
            out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def catalog(src):
    if CAT.is_file():
        with CAT.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    rows = []
    for file in sorted((src / "artifacts/g6/pool/catalog").glob("*.json")):
        if file.stem == "folders":
            continue
        for r in json.loads(file.read_bytes()):
            c = r["content_details"]
            rows.append(
                {
                    "folder": file.stem,
                    "filename": r["filename"],
                    "file_id": r["id"],
                    "bytes": c["size"],
                    "sha256": c["sha256_hash"],
                }
            )
    with (META / "adam_v2_file_inventory.tsv").open(encoding="utf8") as f:
        rows.extend(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 15 * 901 + 601 * 2 + 908:
        raise ValueError("Incomplete folder inventory")
    write_tsv(CAT, rows)
    return rows


class Ranges:
    def __init__(self):
        self.path = CACHE / "ranges"
        self.path.mkdir(parents=True, exist_ok=True)
        self.ledger = CACHE / "network.jsonl"
        # Account conservatively for initial diagnostic connections (32 payload
        # bytes, a 404 HTML body, a redirect and HEAD requests).
        self.reserved = 16384
        if self.ledger.exists():
            self.reserved += sum(
                json.loads(s).get("reserved", 0)
                for s in self.ledger.read_text().splitlines()
            )

    def record(self, obj):
        with self.ledger.open("a", encoding="utf8") as out:
            out.write(json.dumps(obj) + "\n")

    def block(self, i):
        path = self.path / str(i)
        start, end = i * BLOCK, min((i + 1) * BLOCK, SIZE) - 1
        expected = end - start + 1
        if path.exists() and path.stat().st_size == expected:
            return path
        if not hasattr(TLS, "client"):
            TLS.client = requests.Session()
        for attempt in range(4):
            # Includes an allowance for small Mendeley redirect bodies; reserve
            # the entire range even on disconnect so retries cannot overspend.
            with LOCK:
                reserve = expected + 16384
                if self.reserved + reserve > LIMIT:
                    raise RuntimeError("Shared download ceiling reached")
                self.reserved += reserve
                self.record({"block": i, "attempt": attempt, "reserved": reserve})
            got = 0
            try:
                with TLS.client.get(
                    API,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(12, 40),
                ) as res:
                    got += sum(len(r.content) for r in res.history)
                    if (
                        res.status_code != 206
                        or res.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{SIZE}"
                    ):
                        raise RuntimeError(f"Range response {res.status_code} for {i}")
                    temp = path.with_suffix(".part")
                    with temp.open("wb") as out:
                        for chunk in res.iter_content(65536):
                            got += len(chunk)
                            if out.tell() + len(chunk) > expected:
                                raise RuntimeError("Long response body")
                            out.write(chunk)
                    if temp.stat().st_size != expected:
                        raise OSError("Short range body")
                    temp.replace(path)
                return path
            except (requests.RequestException, OSError, RuntimeError) as e:
                if attempt == 3:
                    raise RuntimeError(
                        f"Range {i} failed: {type(e).__name__}"
                    ) from None
                time.sleep(attempt + 1)
            finally:
                with LOCK:
                    self.record({"block": i, "received": got})


class Archive(io.RawIOBase):
    def __init__(self, ranges):
        self.pos, self.ranges = 0, ranges

    def seek(self, offset, whence=0):
        self.pos = (self.pos if whence == 1 else SIZE if whence == 2 else 0) + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        stop = min(SIZE, self.pos + n) if n >= 0 else SIZE
        data = bytearray()
        while self.pos < stop:
            idx, off = divmod(self.pos, BLOCK)
            k = min(stop - self.pos, BLOCK - off)
            with self.ranges.block(idx).open("rb") as handle:
                handle.seek(off)
                data.extend(handle.read(k))
            self.pos += k
        return bytes(data)

    def seekable(self):
        return True


def verify(path, row):
    return (
        path.stat().st_size == int(row["bytes"])
        and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, default=ROOT)
    args = cli.parse_args()
    rows = catalog(args.source_root)
    data = {(r["folder"], r["filename"]): r for r in rows}
    src = args.source_root / "artifacts"
    prior = [
        src / p
        for p in (
            "g7/geometry/original",
            "g6/pool/original",
            "adam-v2/original",
            "adam_fvm_reference_v1/raw",
        )
    ]
    ranges = Ranges()
    remote = Archive(ranges)
    with zipfile.ZipFile(remote) as archive:
        infos = sorted(archive.infolist(), key=lambda x: x.header_offset)
        offsets = [i.header_offset for i in infos] + [archive.start_dir]
        found = {}
        for j, info in enumerate(infos):
            parts = Path(info.filename).parts
            if len(parts) >= 3 and parts[-3] in ("Training Data", "External Test Set"):
                key = parts[-2:]
                if key in data:
                    if key in found:
                        raise ValueError(f"Ambiguous ZIP member {key}")
                    found[key] = (info, offsets[j + 1])
        if set(found) != set(data):
            print("ZIP top names", [i.filename for i in infos[:5]], flush=True)
            raise ValueError(f"Missing {len(set(data) - set(found))} files in archive")
        sets = [[], []]
        for key, row in data.items():
            target = DATA.joinpath(*key)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and verify(target, row):
                continue
            for parent in prior:
                old = parent.joinpath(*key)
                if old.is_file() and verify(old, row):
                    # An independent copy prevents changes to this worktree from
                    # changing frozen bytes in prior projects.
                    target.write_bytes(old.read_bytes())
                    break
            else:
                name = key[-1].lower()
                sets[int(name.startswith(("puv_", "convdata_")))].append(key)
        for keys in sets:
            blocks = set()
            for k in keys:
                info, end = found[k]
                blocks.update(
                    range(info.header_offset // BLOCK, (end - 1) // BLOCK + 1)
                )
            print("Files", len(keys), "compressed blocks", len(blocks), flush=True)
            with ThreadPoolExecutor(max_workers=12) as pool:
                for progress, _ in enumerate(pool.map(ranges.block, sorted(blocks)), 1):
                    if progress % 25 == 0:
                        print("range", progress, "/", len(blocks), flush=True)
            for key in keys:
                info, _ = found[key]
                payload = archive.read(info)
                r = data[key]
                if (
                    len(payload) != int(r["bytes"])
                    or hashlib.sha256(payload).hexdigest() != r["sha256"]
                ):
                    raise ValueError(f"Release SHA mismatch {key}")
                dest = DATA.joinpath(*key)
                temp = dest.with_suffix(".part")
                temp.write_bytes(payload)
                temp.replace(dest)
            print("Restored stage", len(keys), flush=True)


if __name__ == "__main__":
    main()
