"""Prospective fine-grid checks on extreme qualified training responses."""
import argparse
import numpy as np
from g7_reference_queue import OUT, ROOT, read, save, production_rows, mac
from g7_reference_check import checked, compare

PANEL=ROOT/"data/metadata/g7_train_mesh_panel.json"

def freeze():
    src=ROOT/"data/metadata/g7_split.json"
    training=[r for r in production_rows(src) if r["split"]=="train"]
    eligible=[]
    for r in training:
        s=read(OUT/"labels"/r["id"]/"result.json")
        if s["status"]=="passed": eligible.append((r,s))
    chosen={}
    for fam in ("QSGS","RSPM"):
        subset=[(r,s) for r,s in eligible if r["family"]==fam]
        for role,key in (("weakest",lambda r,s:s["drop"]),("strongest",lambda r,s:-s["drop"]),("narrowest",lambda r,s:r["metrics"]["128"]["clearance_px"])):
            r,s=min(subset,key=lambda pair:(key(*pair),pair[0]["id"]))
            if r["id"] not in chosen:chosen[r["id"]]=dict(**r,selected_by=[],factor2_sha256=s["fields_sha256"],factor2_R=s["R"])
            chosen[r["id"]]["selected_by"].append(role)
    obj=dict(prespecified_rule="Among successful frozen primary TRAIN members, per eligible family choose min/max true drop and min native face-connected bottleneck clearance. Ties use lexical ID, retain all roles when the same row is selected twice. Rerun the identical mask/protocol at x4, compare shared core and R against actual production x2, no change to primary qualification. Keep failed fine attempts and diagnostics.",split_sha256_lf=mac.digest_text(src),rows=list(chosen.values()))
    if PANEL.exists():
        assert read(PANEL)==obj
    else: save(PANEL,obj)

def report():
    results=[]
    for row in read(PANEL)["rows"]:
        mask=np.load(ROOT/row["mask_path"])
        folder=OUT/"train_mesh"/row["id"]/"x4-nominal"
        a=checked(OUT/"labels"/row["id"],mask)
        assert a[2]["fields_sha256"]==row["factor2_sha256"]
        fine=read(folder/"result.json")
        rec=dict(id=row["id"],roles=row["selected_by"],family=row["family"],R2=a[2]["R"],status4=fine["status"],process_wall_s=fine["process_wall_s"])
        if fine.get("fields_sha256"):
            assert mac.sha(folder/"fields.npz")==fine["fields_sha256"]
            with np.load(folder/"fields.npz") as f:
                series=compare(a,(f["pressure"],f["active"],fine))
            rec.update(R4=fine["R"],eq_density4=fine["equivalent_density_excursion"],momentum4=fine["trace"][-1]["momentum"],face_spread4=fine["Q_section_range_over_inlet"],**series)
            rec["within_five_percent"]=fine["status"]=="passed" and max(abs(series["R_relative_change"]),series["common_core_relative_L2"])<=.05
        results.append(rec)
    save(ROOT/"reports/g7_training_mesh_sensitivity.json",dict(panel_sha256_lf=mac.digest_text(PANEL),rows=results))
    print(results)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("freeze","report"))
    a=p.parse_args()
    if a.action=="freeze":freeze()
    else:report()
