"""Independently verify the frozen mask hashes, group identities, and prelabel geometry contrast."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
REPORT = ROOT / "reports/g6_split_audit.json"


def verify():
    split = json.loads((META / "g6_split.json").read_bytes())
    sources = {r["sample_id"]: r for name in ("g6_adam_images","g6_adam_extra_images")
               for r in json.loads((META / (name + ".json")).read_bytes())["rows"]}
    candidates = {r["id"]:r for name in ("g6_candidates","g6_extra_candidates")
                  for r in json.loads((META / (name+".json")).read_bytes())["rows"]}
    ids = set(candidates)
    if len(ids) != 496 or ids != set(sources):
        raise ValueError("Unexpected source identity set")
    masks = {}
    for sample,r in candidates.items():
        payload = (ROOT/r["mask_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != r["mask_sha256"] or sources[sample]["sha256"] != r["source_sha256"]:
            raise ValueError("Identity mismatch: "+sample)
        a = np.load(ROOT/r["mask_path"],allow_pickle=False)
        if a.dtype != bool or a.shape != (32,32):
            raise ValueError("Unexpected projection")
        raw_path = Path("artifacts/g6/pool/original") / r["folder"] / sources[sample]["filename"]
        if not (ROOT/raw_path).is_file() and r["parent_id"]:
            raw_path = Path("artifacts/adam-v2/original")/r["folder"]/sources[sample]["filename"]
        if hashlib.sha256((ROOT/raw_path).read_bytes()).hexdigest() != sources[sample]["sha256"]:
            raise ValueError("Corrupted release JPEG")
        masks[sample] = a
    group_splits = defaultdict(set)
    shapes = set()
    included = {r["id"]:r for r in split["rows"]}
    excluded = {r["id"] for r in split["excluded"]}
    if set(included) & excluded or (set(included) | excluded) != ids:
        raise ValueError("Unaccounted candidate or duplicate assignment")
    for sample,r in included.items():
        canonical=min(np.ascontiguousarray(b).tobytes() for j in range(4)
                      for b in (np.rot90(masks[sample],j), np.rot90(masks[sample],j).T))
        if canonical in shapes:
            raise ValueError("Duplicate mask in evaluation")
        shapes.add(canonical)
        key = sources[sample]["parent_id"] or f"ordinal-{sources[sample]['release_stem']}"
        group_splits[key].add(r["split"])
    if any(len(s)>1 for s in group_splits.values()):
        raise ValueError("Shared ordinal or physical parent crosses partitions")
    if any(r["id"] not in included or included[r["id"]]["split"]!="test_id" or
           r["family"] not in included or included[r["family"]]["split"]!="test_family" for r in split["pairs"]):
        raise ValueError("Invalid matched pair")
    a_ids = [pair["id"] for pair in split["pairs"]]
    b_ids = [pair["family"] for pair in split["pairs"]]
    if set(a_ids) != {s for s,r in included.items() if r["split"]=="test_id"} or set(b_ids)!={
            s for s,r in included.items() if r["split"]=="test_family"} or len(set(a_ids))!=len(a_ids) or len(set(b_ids))!=len(b_ids):
        raise ValueError("Incomplete/overlapping matched set")

    def descriptors(id_):
        a=masks[id_]
        r=candidates[id_]
        x=np.count_nonzero(a[:-1]!=a[1:])
        y=np.count_nonzero(a[:,:-1]!=a[:,1:])
        return dict(porosity=float((~a).mean()), interface_faces_per_cell=(x+y)/a.size,
                    axial_face_share=x/(x+y), widest_clearance=r["widest_path_clearance_px"],
                    nonspanning_fraction_of_pores=1-r["through_pore_fraction"]/r["porosity"])

    a,b=[list(map(descriptors,ids)) for ids in (a_ids,b_ids)]
    contrasts={}
    n=len(a)
    for k in a[0]:
        x=np.array([v[k] for v in a])
        y=np.array([v[k] for v in b])
        # Positive class is the held-out Voronoi shape. High score always means larger descriptor.
        ranks=rankdata(np.r_[x,y])
        auc=(ranks[n:].sum()-n*(n+1)/2)/(n*n)
        contrasts[k]=dict(id_median=float(np.median(x)),heldout_median=float(np.median(y)),
                          median_paired_difference=float(np.median(y-x)),heldout_larger=int((y>x).sum()),
                          equal=int((y==x).sum()), heldout_smaller=int((y<x).sum()),
                          unpaired_rank_AUC_larger_is_heldout=float(auc))
    train=[r for r in split["rows"] if r["split"]=="train"]
    if set(r["family"] for r in train)!={"QSGS","RSPM"} or min(included[i]["porosity"] for i in a_ids+b_ids)<min(r["porosity"] for r in train) or max(included[i]["porosity"] for i in a_ids+b_ids)>max(r["porosity"] for r in train):
        raise ValueError("Family or support mismatch")
    return dict(doi="10.17632/576dvrrsdx.2", split_sha256_lf=hashlib.sha256((META/"g6_split.json").read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                verified_images=len(ids),verified_mask_files=len(masks), assigned_unique_D4_masks=len(shapes),
                independent_group_proxy_count=len(group_splits), count_crossing_split=0,
                groups_by_split=dict(Counter(next(iter(s)) for s in group_splits.values())),
                matched_pair_count=n, contrasts=contrasts, interpretation="Geometry-only, no fit and no flow fields opened. AUC is P(held-out descriptor exceeds same-family descriptor) with ties valued at 1/2.")

if __name__=="__main__":
    result=verify()
    REPORT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))
