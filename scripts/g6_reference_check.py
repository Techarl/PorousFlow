"""Recompute the numerical gate from native fields, archived controls, and per-run ledgers."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import g6_reference as ref
from g6_reference_queue import check_cached
from s5b_run import save, sha

ROOT=ref.ROOT
OUTPUT=ROOT/"reports/g6_reference_qualification.json"
REPS=ROOT/"data/metadata/g6_reference_geometries.json"


def archive_controls():
    # Sample one continuum pressure and velocity field, then apply the study's readouts.
    slit=json.loads((ROOT/"data/metadata/matched_slit_v1.json").read_bytes())
    h=12; n=slit["grid"]["n"]; a,b=slit["grid"]["tap_columns"]
    mu=slit["fluid"]["dynamic_viscosity"]; gradient=slit["fluid"]["left_minus_right_pressure"]/(n-1)
    yy=(np.arange(n)-26)%n+.5
    u=np.broadcast_to(np.where(yy<h,gradient*yy*(h-yy)/(2*mu),0)[:,None],(n,n))
    p=np.broadcast_to((n-1-np.arange(n))*gradient,(n,n))
    def readout(ux,pressure):
        dp=pressure[yy<h,a].mean()-pressure[yy<h,b].mean()
        return float(mu*ux[:,a:b+1].mean()*(b-a)/dp)
    sampled=readout(u,p)
    archive=ROOT/"data/metadata/matched_slit_v1_evidence.zip"
    with zipfile.ZipFile(archive) as z, np.load(io.BytesIO(z.read("lbm/fields.npz"))) as native:
        measured=readout(np.where(yy[:,None]<h,native["u"],0),native["p"])
    channels={}
    for name in ("A16","A32"):
        with np.load(ROOT/f"reports/s5b_v1/{name}/snapshot.npz") as ds:
            pp=ds["pressure_x"]; ux=ds["velocity"][...,0]
            l,H=ux.shape
            eta=(np.arange(H)+.5)/H
            shape=6*eta*(1-eta)
            mean=ux[l//2].mean()
            analytic_u=shape*mean/shape.mean()
            gradient=12*mu*mean/(shape.mean()*H**2)
            j,k=l//4,3*l//4
            expected=gradient*(k-np.arange(j,k+1))
            diff=pp[j:k+1]-pp[k]
            channels[name]=dict(velocity_profile_relL2=float(np.linalg.norm(ux[l//2]-analytic_u)/np.linalg.norm(analytic_u)),
                                pressure_line_relL2=float(np.linalg.norm(diff-expected)/np.linalg.norm(expected)),
                                relative_drop=float(diff[0]/expected[0]-1))
    with np.load(ROOT/"reports/s5b_B_fixed_horizon/snapshot.npz") as d:
        density_jump=float(d["rho"][3].mean()-d["rho"][76].mean())
    return dict(A_channels=channels,slit_archive_sha256=sha(archive),slit_continuum_K=h**3/(12*n),
                slit_sampled_K=sampled,slit_lbm_same_readout=measured,slit_fraction_difference=measured/sampled-1,
                historical_B_density_jump=density_jump)


def analyze(row):
    rec=dict(id=row["id"],role=row["role"],porosity=row["porosity"],runs={})
    datasets={}
    for name,scale,drive in (("nominal",1,1.),("half",1,.5),("fine",2,1.)):
        path=ref.STAGE/"controls"/row["id"]/name
        result=check_cached(path,row,scale,drive)
        rec["runs"][name]={k:result.get(k) for k in
                          ["status","step","process_wall_s","rss_peak_B","fields_sha256","mask_sha256","last"]}
        if result["status"] == "passed":
            with np.load(path/"fields.npz") as f:
                # Convert to reference U and coarse lattice units, no fit to field or drop.
                datasets[name]=dict(p=f["pressure"].reshape(40,scale,32,scale).mean((1,3))*scale**2/drive,
                                    active=f["active"].reshape(40,scale,32,scale).all((1,3)),
                                    drop=result["last"]["drop"]*scale**2/drive)
    rec["qualified"]=False
    if len(datasets)!=3: return rec
    coarse=datasets["nominal"]
    changes={}
    for k in ("half","fine"):
        d=datasets[k]
        if not np.array_equal(coarse["active"],d["active"]):
            raise ValueError("Grid refinement changed reference's active topology")
        mask=coarse["active"]
        e=(d["p"]-coarse["p"])[mask]
        changes[k]=dict(field_relL2=float(np.linalg.norm(e)/np.linalg.norm(coarse["p"][mask])),
                        field_rmse=float(np.sqrt(np.mean(e**2))),
                        drop_relative=float((d["drop"]-coarse["drop"])/coarse["drop"]),
                        drop_absolute=float(d["drop"]-coarse["drop"]))
    rec["change"]=changes
    limits=ref.P["qualification"]
    rec["qualified"]=bool(changes["half"]["field_relL2"]<limits["halved_drive_max_relative_normalized_pressure_field_change"]
                         and abs(changes["half"]["drop_relative"])<limits["halved_drive_max_relative_normalized_drop_change"])
    rec["within_two_grid_5pct"]=bool(max(changes["fine"]["field_relL2"],abs(changes["fine"]["drop_relative"]))<.05)
    return rec


def main():
    rows=json.loads(REPS.read_bytes())["rows"]
    result=[analyze(r) for r in rows]
    analytic=archive_controls()
    channel_pass=all(max(abs(v) for v in row.values())<.05 for row in analytic["A_channels"].values())
    qualified=channel_pass and abs(analytic["slit_fraction_difference"])<.05 and all(r["qualified"] for r in result)
    q=dict(qualified=qualified, scope="fixed voxel geometry, 40x32 discrete velocity-driven TRT",
           representatives_sha256_lf=ref.sha_text(REPS),code_and_protocol_sha256_lf=ref.fingerprint(),
           archived_analytic=analytic,cases=result)
    save(OUTPUT,q)
    print("qualification", qualified)
    for r in result: print(r["id"],r["qualified"],r.get("change"))
    return qualified


if __name__=="__main__":
    raise SystemExit(0 if main() else 1)
