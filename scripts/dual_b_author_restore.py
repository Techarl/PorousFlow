"""Restore Adam's two archived CNNs and a pinned Windows CPU reader in the worktree.

python scripts/dual_b_author_restore.py --source-root ../repo
python -m pip install --no-index --no-deps --target artifacts/dual_b_author/lib <printed wheel>
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import requests
from dual_b_data_restore import ROOT, Archive, Ranges

OUT = ROOT / "artifacts/dual_b_author"
META = ROOT / "data/metadata/dual_b_author_files.json"
NAMES = ("VGG19_Perm", "ResNet34_Perm")
VERSION = "2025.3.0"


def fetch(url, cap, path):
    ledger = OUT / "requests.jsonl"
    spent = (
        sum(json.loads(s)["reserved"] for s in ledger.read_text().splitlines())
        if ledger.exists()
        else 0
    )
    # ZIP ranges have a separate 60 MiB ceiling; direct requests share 68 MiB.
    if spent + cap > 68 * 1024**2:
        raise RuntimeError("Author metadata and runtime download budget reached")
    with ledger.open("a", encoding="utf8") as f:
        print(json.dumps({"url": url, "reserved": cap}), file=f)
    temp = path.with_suffix(".partial")
    with requests.get(url, stream=True, timeout=(8, 40), allow_redirects=False) as r:
        r.raise_for_status()
        if r.status_code != 200:
            raise RuntimeError(f"Expected 200 for {url}")
        with temp.open("wb") as f:
            for chunk in r.iter_content(131072):
                if f.tell() + len(chunk) > cap:
                    raise RuntimeError(f"Response exceeds cap {url}")
                f.write(chunk)
    temp.replace(path)


class AuthorRanges(Ranges):
    def __init__(self):
        super().__init__()
        self.ledger = OUT / "ranges.jsonl"
        self.reserved = (
            sum(
                json.loads(s).get("reserved", 0)
                for s in self.ledger.read_text().splitlines()
            )
            if self.ledger.exists()
            else 0
        )

    def block(self, index):
        # The shared data restoration has completed before this process starts.
        from dual_b_data_restore import BLOCK

        if (
            not (self.path / str(index)).exists()
            and self.reserved + 4 * (BLOCK + 16384) > 60 * 1024**2
        ):
            raise RuntimeError("Author model ranges budget reached")
        return super().block(index)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, default=ROOT)
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not META.exists():
        folders = json.loads(
            (args.source_root / "artifacts/g6/pool/catalog/folders.json").read_bytes()
        )
        manifest = []
        for name in NAMES:
            parent = next(f for f in folders if f["name"] == name)
            variables = next(
                f
                for f in folders
                if f.get("parent_id") == parent["id"] and f["name"] == "variables"
            )
            for folder, sub in [(parent, ""), (variables, "variables/")]:
                url = (
                    "https://data.mendeley.com/public-api/datasets/576dvrrsdx/files?folder_id="
                    + folder["id"]
                    + "&version=2"
                )
                dst = OUT / (folder["id"] + ".json")
                if not dst.exists():
                    fetch(url, 65536, dst)
                for row in json.loads(dst.read_bytes()):
                    d = row["content_details"]
                    manifest.append(
                        {
                            "path": name + "/" + sub + row["filename"],
                            "file_id": row["id"],
                            "bytes": d["size"],
                            "sha256": d["sha256_hash"],
                        }
                    )
        META.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    ranges = AuthorRanges()
    with zipfile.ZipFile(Archive(ranges)) as z:
        for r in json.loads(META.read_bytes()):
            member = next(
                i
                for i in z.infolist()
                if i.filename.endswith("/Trained CNNs/" + r["path"])
            )
            d = OUT / r["path"]
            raw = d.read_bytes() if d.exists() else z.read(member)
            if len(raw) != r["bytes"] or hashlib.sha256(raw).hexdigest() != r["sha256"]:
                raise ValueError(f"Publisher hash mismatch {d}")
            d.parent.mkdir(parents=True, exist_ok=True)
            if not d.exists():
                d.write_bytes(raw)
    pj = OUT / "openvino-pypi.json"
    if not pj.exists():
        fetch(f"https://pypi.org/pypi/openvino/{VERSION}/json", 262144, pj)
    record = next(
        r
        for r in json.loads(pj.read_bytes())["urls"]
        if r["filename"].endswith("-cp311-cp311-win_amd64.whl")
    )
    whl = OUT / record["filename"]
    if not whl.exists():
        fetch(record["url"], record["size"], whl)
    if hashlib.sha256(whl.read_bytes()).hexdigest() != record["digests"]["sha256"]:
        raise ValueError("PyPI wheel SHA mismatch")
    print(whl, flush=True)


if __name__ == "__main__":
    main()
