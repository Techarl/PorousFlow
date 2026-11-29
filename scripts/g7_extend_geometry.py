"""Fetch only original synthetic JPEGs in release-ordinal groups reserved for acquisition."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from g6_pool import CACHE, META, ROOT, _accounting, digest, retrieve, write_once
from g7_geometry import AUDIT, BASE, PANEL, row_record

SOURCES = META / "g7_extra_images.json"
EXTRA = META / "g7_extra_geometry.json"


def eligible_groups(rows):
    split6 = json.loads((META / "g6_split.json").read_bytes())
    blocked = {r["group_id"] for r in rows if r["g6_role"]}
    blocked.update(split6["reserved_validation_scan_groups"])
    blocked.update(r["group_id"] for r in json.loads(PANEL.read_bytes())["rows"])
    return {r["group_id"] for r in rows if not r["parent_id"]} - blocked


def catalog_rows(rows):
    virgin = eligible_groups(rows)
    known = {r["id"] for r in rows}
    result = []
    for folder in ("QSGS1","QSGS2","QSGS4","RSPM1","RSPM2","Voronoi1","Voronoi2","Voronoi5"):
        for rec in json.loads((CACHE / "catalog" / (folder+".json")).read_bytes()):
            name = rec["filename"]
            if not name.endswith(".jpg"):
                continue
            ordinal = int(name[:-4])
            sid = f"adam-{folder.lower()}-{ordinal:05d}"
            if f"adam-generation-ordinal-{ordinal:05d}" not in virgin or sid in known:
                continue
            source = rec["content_details"]
            result.append(dict(sample_id=sid, family=folder[:-1],folder=folder,release_stem=ordinal,parent_id=None,
                               filename=name,file_id=rec["id"],sha256=source["sha256_hash"],
                               nbytes=source["size"],url=source["download_url"],
                               cache_path=(BASE / "original" / folder / name).relative_to(ROOT).as_posix()))
    return sorted(result,key=lambda r:r["sample_id"])


def fetch(row):
    dest=ROOT/row["cache_path"]
    if dest.is_file():
        data = dest.read_bytes()
    else:
        data = retrieve(row["url"])
    if len(data)!=row["nbytes"] or digest(data)!=row["sha256"]:
        raise ValueError("Publisher mismatch: "+row["sample_id"])
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        staging = dest.with_suffix(".partial")
        staging.write_bytes(data)
        staging.replace(dest)


def main(workers):
    original = json.loads(AUDIT.read_bytes())["rows"]
    sources = catalog_rows(original)
    write_once(SOURCES,dict(schema="g7-prelabel-geometry-extension-v1",license="CC BY 4.0",doi="10.17632/576dvrrsdx.2",rows=sources))
    start=time.perf_counter()
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch,sources))
    finally:
        with (BASE/"acquisition.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(**_accounting,elapsed_seconds=time.perf_counter()-start))+"\n")
    rows=[row_record(s) for s in sources]
    if len({r["canonical_d4_sha256"] for r in rows+original})!=len(rows)+len(original):
        raise ValueError("Native dihedral-equivalent shapes must share groups")
    write_once(EXTRA,dict(schema="g7-geometry-extension-v1",rows=rows))
    print(len(rows),_accounting,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args().workers)

