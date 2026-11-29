"""Freeze nested geometry-only allocation and later activate an affordable prefix."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from itertools import zip_longest

from g6_pool import META, write_once
from g7_extend_geometry import EXTRA, eligible_groups
from g7_geometry import AUDIT, PANEL

RESERVE = META / "g7_geometry_reserve.json"
SPLIT = META / "g7_split.json"
SEEN = ("QSGS", "RSPM")


def rank(key):
    return hashlib.sha256(("porousflow-g7-split-v1/" + key).encode()).hexdigest()


def native(row):
    return row["metrics"]["128"]


def stratified_order(rows, max_count, used=()):
    """Rotate across family and three porosity bins; alternate severed and other shapes."""
    pools=defaultdict(list)
    for r in rows:
        phi=native(r)["porosity"]
        if r["family"] not in SEEN or not native(r)["face_spans"] or not .16 <= phi < .78:
            continue
        band=sum(phi>=cut for cut in (.46,.62))
        pools[r["family"],band].append(r)
    chosen=[]
    used=set(used)
    for key in pools:
        pools[key].sort(key=lambda r:rank(r["id"]))
    while len(chosen)<max_count:
        n=len(chosen)
        for fam in SEEN:
            for band in (0,1,2):
                options=[r for r in pools[fam,band] if r["group_id"] not in used]
                if not options:
                    continue
                # Restore under-represented pathways. Within each bin start from a
                # surviving shape, then a severed one, then alternate when possible.
                count=sum(r["family"]==fam and sum(native(r)["porosity"]>=x for x in (.46,.62))==band for r in chosen)
                severed=bool(count%2)
                selected=next((r for r in options if (r["metrics"]["32"]["face_spans"]==0)==severed),options[0])
                chosen.append(selected)
                used.add(selected["group_id"])
                if len(chosen)==max_count:
                    return chosen
        if len(chosen)==n:
            break
    return chosen


def reserve():
    base=json.loads(AUDIT.read_bytes())["rows"]
    new=json.loads(EXTRA.read_bytes())["rows"]
    virgin=eligible_groups(base)
    # New prospective cases must have a newly recovered image AND an untouched
    # ordinal, even where a different geometry with that ordinal was geometry-screened.
    prospective=[r for r in new if r["group_id"] in virgin and native(r)["face_spans"]]
    used=set()
    high=[]
    for k in range(18):
        fam=SEEN[k%2]
        options=[r for r in prospective if r["family"]==fam and native(r)["porosity"]>=.80 and r["group_id"] not in used]
        if not options:
            break
        top=min(options,key=lambda r:rank("high/"+r["id"]))
        used.add(top["group_id"])
        high.append(top)
    pairs=[]
    for _ in range(8):
        for band,(lo,hi) in enumerate(((.35,.46),(.46,.58),(.58,.72))):
            options=[r for r in prospective if r["group_id"] not in used and lo<=native(r)["porosity"]<hi]
            opt=[(a,b) for a in options if a["family"] in SEEN for b in options if b["family"]=="Voronoi"
                 and a["group_id"]!=b["group_id"] and abs(native(a)["porosity"]-native(b)["porosity"])<=.025]
            if opt and len(pairs)<21:
                fam=SEEN[len(pairs)%2]
                a,b=min(opt,key=lambda pair:(pair[0]["family"]!=fam,abs(native(pair[0])["porosity"]-native(pair[1])["porosity"]),rank(pair[0]["id"]+pair[1]["id"])))
                used.update((a["group_id"],b["group_id"]))
                pairs.append((a,b))
    controls=json.loads(PANEL.read_bytes())["rows"]
    control_groups={r["group_id"] for r in controls}
    historical_tests={r["group_id"] for r in base if (r["g6_role"] or "").startswith("test")}
    train6={r["group_id"] for r in base if r["g6_role"]=="train"}
    available=[r for r in base+new if r["group_id"] not in used|control_groups|historical_tests and not r["parent_id"]]
    dev=stratified_order([r for r in available if r["group_id"] not in train6],36)
    dev_groups={r["group_id"] for r in dev}
    dev6={r["group_id"] for r in base if r["g6_role"]=="dev"}
    train=stratified_order([r for r in available if r["group_id"] not in dev_groups|dev6],120)
    real=sorted([r for r in base if r["parent_id"] and r["id"] not in {c["id"] for c in controls}],key=lambda r:rank("real/"+r["id"]))
    real_by_parent=[[r for r in real if r["parent_id"]==parent] for parent in sorted({r["parent_id"] for r in real})]
    real=[r for pair in zip_longest(*real_by_parent) for r in pair if r]
    ids=lambda rows:[r["id"] for r in rows]
    panels={"train":ids(train),"dev":ids(dev),"test_id":ids(a for a,b in pairs),"test_family":ids(b for a,b in pairs),
            "test_porosity":ids(high),"real_dev":ids(real)}
    previous={r["id"] for r in base if r["g6_role"]}
    unique=previous|{r["id"] for r in controls}|{key for panel in panels.values() for key in panel}
    if len(unique)>512: raise ValueError("Prebudget maximum panel exceeds total distinct geometry allowance")
    result=dict(schema="g7-reserved-v1",source="Geometry only; first release-independent images of unexposed ordinal groups for confirmation",
                policy="Prefixes immutable. Train and development have one independent ordinal per geometry. Rotation across family/porosity bins and preference for alternating coarse severance status give nested coverage. Previously reported G6 synthetic test groups excluded from new training, dev and confirmation. Geometry and flow controls excluded from fitting; native material parents are development stress only.",
                group_proxy="Five-digit synthetic release ordinal across all folders; release does not record generator seeds. Real parent shared by all slices.",
                source_sha256={p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in [AUDIT,EXTRA,PANEL]},
                virgin_ordinal_groups=len(virgin),historical_formal_count=len(previous),cumulative_max_distinct=len(unique),panels=panels)
    write_once(RESERVE,result)
    return result


def activate(sizes, challenge):
    panels=reserve()["panels"]
    all_rows={r["id"]:r for doc in (AUDIT,EXTRA) for r in json.loads(doc.read_bytes())["rows"]}
    if len(sizes)!=5 or any(n<0 for n in sizes): raise ValueError("Expected five nonnegative prefix lengths")
    n_train,n_dev,n_pair,n_high,n_real=sizes
    sizes=dict(train=n_train,dev=n_dev,test_id=n_pair,test_family=n_pair,test_porosity=n_high,real_dev=n_real)
    rows=[]
    for split,cap in sizes.items():
        if len(panels[split])<cap: raise ValueError(f"{split} exceeds frozen pool ({cap}>{len(panels[split])})")
        for i,key in enumerate(panels[split][:cap]):
            r=all_rows[key]
            rows.append(dict(**r,split=split,prefix_rank=i+1,porosity=native(r)["porosity"],clearance_px=native(r)["clearance_px"]))
    if challenge:
        ext = json.loads((META/"g7_expansion_reserve.json").read_bytes())["test_topology"]
        all_rows.update({r["id"]:r for r in json.loads((META/"g7_expansion_geometry.json").read_bytes())["rows"]})
        included={r["id"] for r in rows if r["split"]=="test_family"}
        extra=[v for v in ext if v["matched_parent_proxy_main_id"] in included][:challenge]
        if len(extra)!=challenge: raise ValueError("Too few eligible topology siblings in the chosen matched prefix")
        for i,v in enumerate(extra,1):
            r=all_rows[v["sample_id"]]
            rows.append(dict(**r,split="test_topology",prefix_rank=i,porosity=native(r)["porosity"],clearance_px=native(r)["clearance_px"],
                             paired_main_family_id=v["matched_parent_proxy_main_id"]))
        sizes["test_topology"]=len(extra)
    groups=defaultdict(set)
    for r in rows: groups[r["group_id"]].add(r["split"])
    if any(len(roles)>1 and roles!={"test_family","test_topology"} for roles in groups.values()):
        raise ValueError("Group overlap across fitting, validation or different confirmation groups")
    old={r["id"] for r in all_rows.values() if r["g6_role"]}|{r["id"] for r in json.loads(PANEL.read_bytes())["rows"]}
    train_sizes=sorted({max(1,round(n_train/3)),max(1,round(2*n_train/3)),n_train})
    if n_train>0:
        tr=[r["porosity"] for r in rows if r["split"]=="train"]
        if any(r["porosity"]<=max(tr) for r in rows if r["split"]=="test_porosity"):
            raise ValueError("Porosity extrapolation lost")
    result=dict(schema="g7-native-split-v1",reserve_sha256_lf=hashlib.sha256(RESERVE.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                nested_train_sizes=train_sizes,by_role=sizes,native_domain="Original 128x128 core; enrollment fixed before numerical labels.",
                cumulative_distinct_geometries=len(old|{r["id"] for r in rows}),rows=rows)
    write_once(SPLIT,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activate",nargs=5,type=int,metavar=("TRAIN","DEV","PAIRS","HIGH","REAL"))
    parser.add_argument("--challenge",type=int,default=0,choices=range(9))
    args=parser.parse_args()
    if args.activate:
        print(activate(args.activate,args.challenge)["by_role"])
    else:
        r=reserve()
        print({k:len(v) for k,v in r["panels"].items()},r["cumulative_max_distinct"])

