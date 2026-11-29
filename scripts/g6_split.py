"""Freeze geometry-grouped splits using shape and measured cost only, before model evaluation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import g6_pool as g

RESULT = g.META / "g6_split.json"
SEEN = ("QSGS", "RSPM")
BANDS = ((.36,.43),(.43,.50),(.50,.57),(.57,.64),(.64,.71),(.71,.78))


def group(r):
    return r["parent_id"] or f"adam-generation-ordinal-{r['release_stem']:05d}"


def select(emit):
    source = json.loads(g.CANDIDATES.read_bytes())["rows"]
    rows = source + json.loads((g.META / "g6_extra_candidates.json").read_bytes())["rows"]
    if len(rows) > 512 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Candidate ceiling or unique identity violated")
    if len({r["canonical_core_sha256"] for r in rows}) != len(rows):
        raise ValueError("Identical or dihedrally equivalent core masks require joint grouping")
    # The first 60 candidate geometries were inspected for validation controls.
    reserved = {group(r) for r in source[:60]}
    reps = {group(r) for r in json.loads(g.REPS.read_bytes())["rows"]}
    active = [r for r in rows if r["spans"] > 0 and r["native_spans"] > 0]
    used = set(reps)
    split = {}
    pairs = []
    def assign(r, split_name):
        split[r["id"]] = dict(r, group_id=group(r), split=split_name)
        used.add(group(r))

    for r in active:
        if r["parent_id"]:
            assign(r, "real_dev")

    # Fix geometry-only train anchors before matching. This proves actual training support.
    for family in SEEN:
        eligible = sorted((r for r in active if r["family"]==family and group(r) not in used
                           and .20 <= r["porosity"] < .78), key=lambda r:(r["porosity"],r["id"]))
        pinned = {group(eligible[round(i*(len(eligible)-1)/15)]) for i in range(16)}
        for row in eligible:
            if group(row) in pinned:
                assign(row, "train")
    anchors = [r for r in split.values() if r["split"]=="train"]
    limits = min(r["porosity"] for r in anchors), max(r["porosity"] for r in anchors)
    tails = [r for r in active if r["family"] in SEEN and r["porosity"] >= .78 and group(r) not in reserved]
    for family in SEEN:
        count = 0
        for r in sorted((r for r in tails if r["family"] == family), key=lambda r:g.rank("extra/"+r["id"])):
            if group(r) not in used and count < 12:
                assign(r, "test_porosity")
                count += 1

    # Sample one unseen family, pair each held-out geometry to a new seen-family geometry.
    # Within each band, rank candidate pairs by porosity distance then a fixed tie breaker.
    # Round-robin across bins to avoid a single concentration driving the test set.
    options = []
    for a,b in BANDS:
        eligible = [r for r in active if not r["parent_id"] and group(r) not in reserved
                    and group(r) not in used and a <= r["porosity"] < b
                    and limits[0] <= r["porosity"] <= limits[1]
                    and min(abs(t["porosity"]-r["porosity"]) for t in anchors) <= .025]
        candidates = [(h,v) for h in eligible if h["family"]=="Voronoi"
                      for v in eligible if v["family"] in SEEN and abs(h["porosity"]-v["porosity"])<=.025]
        candidates.sort(key=lambda pair:(abs(pair[0]["porosity"]-pair[1]["porosity"]),
                                         g.rank(pair[0]["id"]+pair[1]["id"])))
        options.append(candidates)
    for _ in range(8):
        for band, opts in zip(BANDS, options):
            if len(pairs) == 36:
                break
            for h,v in opts:
                if group(h) in used or group(v) in used:
                    continue
                assign(h,"test_family")
                assign(v,"test_id")
                pairs.append(dict(id=v["id"], family=h["id"], phi_id=v["porosity"],
                                  phi_family=h["porosity"], band=band))
                break

    remaining = [r for r in active if r["family"] in SEEN and group(r) not in used and .20 <= r["porosity"] < .78]
    for fam in SEEN:
        subset = [r for r in remaining if r["family"]==fam]
        groups = sorted({group(r) for r in subset}, key=lambda s:g.rank("dev/"+s))
        dev = set(groups[:max(1,round(len(groups)*.15))])
        for r in subset:
            assign(r,"dev" if group(r) in dev else "train")
    by_group = defaultdict(set)
    for r in split.values():
        by_group[group(r)].add(r["split"])
    if any(len(v)!=1 for v in by_group.values()):
        raise ValueError("Group leakage")
    training = [r for r in split.values() if r["split"]=="train"]
    train_range=min(r["porosity"] for r in training),max(r["porosity"] for r in training)
    for r in split.values():
        if r["split"] in ("test_id","test_family"):
            if not train_range[0] <= r["porosity"] <= train_range[1]:
                raise ValueError("Matched sample outside train range")
    output = dict(schema="g6-split-v1", role="pre-label protocol freeze", seen_families=SEEN,
                  heldout_family="Voronoi", group_policy="Shared synthetic filename ordinal across parameter folders kept together. One folder family per ordinal. D4 canonical core hash checked globally. Unknown actual seeds. Registered real parents grouped.",
                  feasibility_groups_excluded=sorted(reps), reserved_validation_scan_groups=sorted(reserved),
                  matching="Greedy lowest absolute porosity difference between distinct ordinal groups within six fixed bands, caliper 0.025, round-robin up to 36 pairs, only geometry available at allocation.",
                  train_porosity_range=train_range, pairs=pairs, count_by_split=dict(Counter(r["split"] for r in split.values())),
                  candidate_count=len(rows), both_face_spanning=len(active), rows=sorted(split.values(),key=lambda r:r["id"]),
                  excluded=[dict(id=r["id"], reasons=reason(r,used,reps,reserved))
                            for r in rows if r["id"] not in split])
    if emit:
        # Round-trip tuples so re-running against an existing file verifies JSON equality.
        g.write_once(RESULT,json.loads(json.dumps(output)))
    print(json.dumps({k:output[k] for k in ("candidate_count","both_face_spanning","count_by_split","train_porosity_range")}))
    print("groups", {s:len({r["group_id"] for r in split.values() if r["split"]==s}) for s in output["count_by_split"]})


def reason(r,used,reps,reserved):
    if not r["native_spans"] or not r["spans"]:
        return "no_native_or_projected_face_spanning_path"
    if group(r) in reps:
        return "numerical_feasibility_group"
    if group(r) in used:
        return "group_already_allocated_or_outside_training_porosity"
    if r["family"]=="Voronoi" and group(r) in reserved:
        return "reserved_geometry_screen"
    return "outside_defined_porosity_or_matched_cohort"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    select(parser.parse_args().freeze)
