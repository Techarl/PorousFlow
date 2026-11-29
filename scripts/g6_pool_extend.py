"""Expand the preregistration candidate scan, keeping release ordinals inside one family."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import g6_pool as g


def main():
    started = time.monotonic()
    initial = json.loads(g.IMAGES.read_bytes())["rows"]
    extras_path = g.META / "g6_adam_extra_images.json"
    if extras_path.exists():
        extra = json.loads(extras_path.read_bytes())["rows"]
    else:
        folders = json.loads((g.CACHE / "catalog/folders.json").read_bytes())
        catalog = {r["name"]: r for r in folders if r["name"] in {x["folder"] for x in initial if not x["parent_id"]}}
        extra = []
        for folder in sorted(catalog):
            source = sorted((r for r in initial if r["folder"] == folder),
                            key=lambda r: g.rank("extension/" + r["sample_id"]))[:12]
            family = folder[:-1]
            alternate = family + str(1 + int(folder[-1]) % 5)
            _, inventory = g.catalog(catalog[alternate])
            for row in source:
                item = inventory[row["filename"]]
                c = item["content_details"]
                extra.append(dict(sample_id=f"adam-{alternate.lower()}-{row['release_stem']:05d}", folder=alternate,
                                  parent_id=None, family=family, release_stem=row["release_stem"], filename=row["filename"],
                                  file_id=item["id"], sha256=c["sha256_hash"], nbytes=c["size"], url=c["download_url"]))
        g.write_once(extras_path, {"rows": extra})
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(g.characterize, extra))
    g.write_once(g.META / "g6_extra_candidates.json", {"rows":rows})
    with (g.CACHE / "runs.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(**g._accounting,elapsed_seconds=time.monotonic()-started))+"\n")
    print(g._accounting)


if __name__=="__main__":
    main()
