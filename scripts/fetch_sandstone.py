"""Download exactly the four v2 sandstone files in the committed manifest."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT/"data/metadata/mendeley-v2.json").read_text("utf-8-sig"))
for entry in manifest:
    if not entry["filename"].startswith(("smooth_", "rough_")):
        continue
    dest = ROOT/"data/raw"/entry["filename"]
    dest.parent.mkdir(exist_ok=True, parents=True)
    candidate = dest
    if not dest.exists():
        with NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as out:
            candidate = Path(out.name)
            with urlopen(entry["url"], timeout=90) as response:
                copyfileobj(response, out, 1024*1024)
    with candidate.open("rb") as stream:
        if candidate.stat().st_size != entry["size"] or hashlib.file_digest(stream,"sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"Integrity failure: {candidate}")
    if candidate != dest:
        os.link(candidate, dest)
        candidate.unlink()
    print("Verified", dest.name)
