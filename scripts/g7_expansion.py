"""Reserve additional train groups, group-weighted siblings, and topology challenge cases."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time

from filelock import FileLock

from g6_pool import CACHE, META, ROOT, _accounting, write_once
from g7_extend_geometry import EXTRA, fetch
from g7_geometry import AUDIT, BASE, PANEL, row_record
from g7_split import RESERVE, SEEN, SPLIT, native, rank, stratified_order

IMAGES = META/"g7_expansion_images.json"
GEOMETRY = META/"g7_expansion_geometry.json"
EXPAND = META/"g7_expansion_reserve.json"
EXPANDED = META/"g7_split_expanded.json"


def read(path):
    return json.loads(path.read_bytes())


def membership(rows):
    panels=read(RESERVE)["panels"]
    groups=lambda ids:{rows[i]["group_id"] for i in ids}
    forbidden={r["group_id"] for r in rows.values() if (r["g6_role"] or "").startswith("test") or r["g6_role"] in ("control","real_dev","dev")}
    forbidden.update(r["group_id"] for r in read(PANEL)["rows"])
    for key,ids in panels.items():
        if key!="train":
            forbidden.update(groups(ids))
    seen=groups(panels["train"])
    new={r["group_id"] for r in rows.values() if not r["parent_id"]}-forbidden-seen
    return new,seen,groups(panels["test_family"])


def sources(rows):
    new,seen,topology=membership(rows)
    folders=[fam+str(i) for fam in ("RSPM","QSGS","Voronoi") for i in range(1,6)]
    out=[]
    for folder in folders:
        for rec in read(CACHE/"catalog"/(folder+".json")):
            name=rec["filename"]
            if not name.endswith(".jpg"):
                continue
            ordinal=int(name[:-4])
            group=f"adam-generation-ordinal-{ordinal:05d}"
            enroll=(group in new and folder[:-1] in SEEN or group in seen and folder in ("QSGS1","RSPM2","QSGS3")
                    or group in topology and folder.startswith("Voronoi"))
            key=f"adam-{folder.lower()}-{ordinal:05d}"
            if not enroll or key in rows:
                continue
            c=rec["content_details"]
            out.append(dict(sample_id=key,folder=folder,filename=name,file_id=rec["id"],sha256=c["sha256_hash"],
                            nbytes=c["size"],url=c["download_url"],release_stem=ordinal,family=folder[:-1],
                            parent_id=None,cache_path=(BASE/"original"/folder/name).relative_to(ROOT).as_posix()))
    return sorted(out,key=lambda r:r["sample_id"])


def collect(workers):
    base={r["id"]:r for f in (AUDIT,EXTRA) for r in read(f)["rows"]}
    originals=sources(base)
    write_once(IMAGES,dict(schema="g7-expansion-jpeg-eligibility-v1",rows=originals))
    tick=time.perf_counter()
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch,originals))
    finally:
        with (BASE/"acquisition.jsonl").open("a",encoding="utf8") as out:
            out.write(json.dumps(dict(**_accounting,elapsed_seconds=time.perf_counter()-tick))+"\n")
    additional=[row_record(s) for s in originals]
    write_once(GEOMETRY,dict(schema="g7-expansion-geometry-v1",rows=additional))
    rows=base|{r["id"]:r for r in additional}
    if len({r["canonical_d4_sha256"] for r in rows.values()})!=len(rows):
        raise ValueError("Unexpected D4 duplicates in candidate population")
    return rows


def design(rows):
    """Make every acquisition, fit role, and selection decision using geometry only."""
    new,seen,_=membership(rows)
    main=read(RESERVE)["panels"]
    admitted={i for v in main.values() for i in v}
    # One independent shape per unused group, preserving spread across phi and family.
    unused=[r for r in rows.values() if r["group_id"] in new]
    first=stratified_order(unused,100)
    if len(first)<len(new):
        leftover=new-{r["group_id"] for r in first}
        for g in sorted(leftover):
            opts=[r for r in unused if r["group_id"]==g and r["family"] in SEEN and native(r)["face_spans"] and .16<=native(r)["porosity"]<.80]
            if opts:
                first.append(min(opts,key=lambda r:rank("extra-end/"+r["id"])))
    # A second member contributes only conditional within-ordinal evidence. Rotate
    # three needs (weak hydraulic response proxy, lost pathways, narrow throat).
    opts=[r for r in rows.values() if r["group_id"] in seen and r["id"] not in admitted and r["family"] in SEEN
          and native(r)["face_spans"] and .16<=native(r)["porosity"]<.80]
    siblings=[]
    target=100-len(first)
    taken=set()
    for j in range(target):
        feasible=[r for r in opts if r["group_id"] not in taken]
        if not feasible:
            break
        if j%3==0:
            order=lambda r:(-native(r)["porosity"],-native(r)["clearance_px"])
        elif j%3==1:
            order=lambda r:(r["metrics"]["32"]["face_spans"]!=0,native(r)["clearance_px"])
        else:
            order=lambda r:(native(r)["clearance_px"],-native(r)["porosity"])
        c=min(feasible,key=lambda r:(order(r),rank("sibling/"+r["id"])))
        siblings.append(c)
        taken.add(c["group_id"])
    topology=[]
    for main_id in main["test_family"]:
        g=rows[main_id]["group_id"]
        opts=[r for r in rows.values() if r["group_id"]==g and r["family"]=="Voronoi"
              and r["id"] not in admitted and native(r)["face_spans"] and not r["metrics"]["32"]["face_spans"]
              and r["g6_role"] is None and r["id"] not in {a["id"] for a in read(AUDIT)["rows"]}]
        if opts:
            c=min(opts,key=lambda r:rank("topology/"+r["id"]))
            topology.append({"sample_id":c["id"],"group_id":g,"matched_parent_proxy_main_id":main_id})
            if len(topology)==8:break
    old={r["id"] for r in rows.values() if r["g6_role"]}|{r["id"] for r in read(PANEL)["rows"]}
    n=len(old|admitted|{r["id"] for r in first+siblings}|{r["sample_id"] for r in topology})
    if n>512:raise ValueError("Cumulative unique geometry cap")
    result=dict(schema="g7-expansion-reservation-v1",role="Conditional training coverage and fresh native-connected/32-severed exploratory test",
                independent_first=[r["id"] for r in first],train_siblings=[r["id"] for r in siblings],
                train_weighting="One total unit of training mass per ordinal; divide by the number of selected sibling shapes.",
                test_topology=topology,cumulative_max_distinct=n)
    write_once(EXPAND,result)
    return result


def expanded_document(n):
    base=read(SPLIT);extra=read(EXPAND)
    recorded={r["id"]:r for p in (AUDIT,EXTRA,GEOMETRY) for r in read(p)["rows"]}
    if base["by_role"]["train"]!=len(read(RESERVE)["panels"]["train"]):
        raise ValueError("Expanded data follow the full independent-group training prefix")
    source=extra["independent_first"]+extra["train_siblings"]
    if not 0<n<=len(source):raise ValueError("Expansion length outside frozen prefix")
    rows=list(base["rows"])
    for i,key in enumerate(source[:n],start=base["by_role"]["train"]+1):
        r=recorded[key]
        rows.append(dict(**r,split="train",prefix_rank=i,porosity=native(r)["porosity"],clearance_px=native(r)["clearance_px"]))
    groups=Counter(r["group_id"] for r in rows if r["split"]=="train")
    held={r["group_id"] for r in rows if r["split"]!="train"}
    if held.intersection(groups):raise ValueError("Group leak")
    for r in rows:
        if r["split"]=="train":
            r["group_weight"]=1/groups[r["group_id"]]
    sizes=dict(base["by_role"]);sizes["train"]+=n
    old={r["id"] for r in recorded.values() if r["g6_role"]}|{r["id"] for r in read(PANEL)["rows"]}
    obj = dict(
        **{
            k: v
            for k, v in base.items()
            if k
            not in (
                "rows",
                "by_role",
                "cumulative_distinct_geometries",
                "nested_train_sizes",
            )
        },
        by_role=sizes,
        cumulative_distinct_geometries=len(old | {r["id"] for r in rows}),
        nested_train_sizes=base["nested_train_sizes"] + [sizes["train"]],
        training_groups=len(groups),
        number_extra=n,
        rows=rows,
    )
    return obj


def version_path(destination, n):
    return destination.with_name(f"{destination.stem}_{n:03d}{destination.suffix}")


def publish_split(path, payload, *, replace=False):
    # A crash cannot expose half a JSON document. Immutable versions never get overwritten.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        stage = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            if replace:
                os.replace(stage, path)
            else:
                try:
                    os.link(stage, path)
                except FileExistsError:
                    if path.read_bytes().replace(b"\r\n", b"\n") != payload.replace(
                        b"\r\n", b"\n"
                    ):
                        raise ValueError(
                            f"Changed immutable expansion: {path}"
                        ) from None
        finally:
            handle.close()
            stage.unlink(missing_ok=True)


def activate(n, destination=EXPANDED, lock=None):
    """Publish one pre-reserved training prefix under its own identity and advance the current alias."""
    destination = Path(destination)
    proposed = expanded_document(n)
    future = (json.dumps(proposed, indent=2, allow_nan=False) + "\n").encode("utf8")
    lock = BASE / "expansion-activation.lock" if lock is None else Path(lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=30):
        versions = destination.parent.glob(
            destination.stem + "_[0-9][0-9][0-9]" + destination.suffix
        )
        if any(int(v.stem.rsplit("_", 1)[-1]) > n for v in versions):
            raise ValueError("Cannot regress an already published expansion")
        current = destination.read_bytes() if destination.exists() else None
        count = 0
        if current is not None:
            record = json.loads(current)
            count = record.get("number_extra")
            if type(count) is not int or count > n:
                raise ValueError("Cannot replace an unrecognized or larger expansion")
            old = expanded_document(count) if count != n else proposed
            old_bytes = (json.dumps(old, indent=2, allow_nan=False) + "\n").encode(
                "utf8"
            )
            if current.replace(b"\r\n", b"\n") != old_bytes:
                raise ValueError(
                    "Current expansion differs from its frozen geometry reservation"
                )
            publish_split(version_path(destination, count), current)
        publish_split(version_path(destination, n), future)
        if current is None or count != n:
            publish_split(destination, future, replace=True)
    print(
        proposed["by_role"],
        "training_groups",
        proposed["training_groups"],
        "version",
        version_path(destination, n).name,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--activate", type=int)
    a = p.parse_args()
    if a.activate is None:
        res = design(collect(a.workers))
        print(
            len(res["independent_first"]),
            len(res["train_siblings"]),
            len(res["test_topology"]),
            res["cumulative_max_distinct"],
        )
    else:
        activate(a.activate)
