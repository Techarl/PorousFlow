"""Independent native-label QA, numerical-resource ledger and dataset completeness check."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

import g6_reference as ref
from g6_reference_queue import check_cached
from s5b_run import save

ROOT=ref.ROOT
SPLIT=ROOT/"data/metadata/g6_split.json"
QUAL=ROOT/"reports/g6_reference_qualification.json"
OUT=ROOT/"reports/g6_reference_dataset.json"


def validate(row):
    dest=ref.STAGE/"labels"/row["id"]
    run=check_cached(dest,row,1,1.)
    counts=dict(id=row["id"],split=row["split"],family=row["family"],group_id=row["group_id"],
                status=run["status"],steps=run.get("step"),solver_process_wall_s=run["process_wall_s"],
                mask_sha256=row["mask_sha256"],fields_sha256=run.get("fields_sha256"),
                history_sha256=run.get("history_sha256"),rss_peak_B=run.get("rss_peak_B"))
    if run["status"]!="passed": return counts
    trace=[json.loads(s) for s in (dest/"history.jsonl").read_text(encoding="utf8").splitlines()]
    steps=[v["step"] for v in trace]
    assert steps==list(range(ref.P["window"],run["step"]+1,ref.P["window"]))
    assert trace[-1]==run["last"]
    g=ref.G
    for v in trace[-(ref.P["consecutive_windows"]+ref.P["confirmation_windows"]):]:
        assert v["step"]>=ref.P["min_steps"] and v["drop"]>0 and v["port_in"]>0 and v["port_out"]>0
        assert v["mach"]<g["peak_mach"] and v["density_excursion"]<g["relative_density_excursion"]
        assert v["link_flux_spread"]<g["face_flux_range_over_inlet"]
        assert abs(v["link_ledger"]["closure_error"])<g["link_ledger_absolute_closure"]
        assert ref.stable(v["changes"])
    assert ref.stable(trace[-1]["confirmation"])
    solid,active,through=ref.domain(np.load(ROOT/row["mask_path"]),1)
    assert through
    with np.load(dest/"fields.npz") as f:
        np.testing.assert_array_equal(f["solid"],solid)
        np.testing.assert_array_equal(f["active"],active)
        rho=f["rho"];u=f["velocity"];p=f["pressure"]
        assert rho.shape==p.shape==solid.shape==(40,32) and u.shape==(40,32,2)
        np.testing.assert_array_equal(f["pressure_lattice"],(rho-1)/3)
        np.testing.assert_array_equal(p,np.where(active,(rho-1)/3-((rho-1)/3)[37:39].mean(),0))
        q=f["face_mass_flux"]
        assert q.shape==(41,) and q.min()>0
        last=trace[-1]
        for actual,expected in ((p[1:3].mean()-p[37:39].mean(),last["drop"]),
                               (np.ptp(q)/q[0],last["link_flux_spread"]),
                               (np.abs(rho[active]-1).max(),last["density_excursion"]),
                               (np.linalg.norm(u[active],axis=1).max()*np.sqrt(3),last["mach"])):
            np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-18)
        np.testing.assert_allclose(f["mass_flux_x"],np.where(active,rho*u[:,:,0],0).sum(axis=1))
    counts.update(drop_lattice=last["drop"],mach=last["mach"],density_excursion=last["density_excursion"],
                  link_flux_spread=last["link_flux_spread"],sealed_cells=run["sealed_cells"],
                  confirmation=last["confirmation"])
    return counts


def main():
    rows=json.loads(SPLIT.read_bytes())["rows"]
    results=[validate(row) for row in rows]
    counts=Counter((r["split"],r["status"]) for r in results)
    passed=[r for r in results if r["status"]=="passed"]
    costs={name:sum(json.loads(p.read_bytes())["process_wall_s"] for p in (ref.STAGE/name).rglob("resource.json"))
           for name in ("controls","probe","work","labels")}
    by_status={}
    for r in results: by_status[r["status"]]=by_status.get(r["status"],0)+r["solver_process_wall_s"]
    receipt=dict(protocol_sha256_lf=ref.sha_text(ref.PROTOCOL),split_sha256_lf=ref.sha_text(SPLIT),
                 qualification_sha256_lf=ref.sha_text(QUAL),code_and_protocol_sha256_lf=ref.fingerprint(),
                 enrollment=len(rows),passed=len(passed),counts_by_split_and_status={f"{s}/{t}":n for (s,t),n in counts.items()},
                 inclusive_cpu_solver_process_seconds=costs,production_cost_by_status=by_status,
                 peak_rss_B=max(r["rss_peak_B"] or 0 for r in results),
                 production_max_mach=max(r["mach"] for r in passed),production_max_density_excursion=max(r["density_excursion"] for r in passed),
                 production_max_flux_spread=max(r["link_flux_spread"] for r in passed),cases=results)
    save(OUT,receipt)
    print({k:v for k,v in receipt.items() if k not in ("cases","code_and_protocol_sha256_lf")})


if __name__=="__main__":
    main()
