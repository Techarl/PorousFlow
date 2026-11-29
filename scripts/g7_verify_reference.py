"""Independently recompute mesh differences and verify available native pressure and flux arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
from g7_native_data import FIX, ROOT, digest, document, read_case, selected_split


def verify_controls():
    panel = document(ROOT / "data/metadata/g7_controls.json")["rows"]
    rows = []
    for r in panel:
        base = ROOT / "artifacts/g7_reference/controls" / r["id"]
        paths = sorted(
            base.glob("x*-nominal"), key=lambda p: int(p.name.split("-")[0][1:])
        )
        previous = None
        for path in paths:
            rec = document(path / "result.json")
            data = {
                "id": r["id"],
                "family": r["family"],
                "grid": int(path.name.split("-")[0][1:]),
                "status": rec["status"],
            }
            if rec["status"] == "passed":
                c = read_case(r, path)
                data.update(
                    Q=c.flux, drop=FIX.drop(c.pressure), R=FIX.drop(c.pressure) / c.flux
                )
                if previous is not None and previous[0] * 2 == data["grid"]:
                    a = previous[1]
                    mask = c.active[FIX.core]
                    delta = (a.pressure[FIX.core] - c.pressure[FIX.core])[mask]
                    dp = np.linalg.norm(delta) / np.linalg.norm(
                        c.pressure[FIX.core][mask]
                    )
                    dr = abs(FIX.drop(a.pressure) / a.flux - data["R"]) / data["R"]
                    data.update(
                        pressure_relative_l2=float(dp),
                        R_relative=float(dr),
                        pass_5pct=bool(max(dp, dr) <= 0.05),
                    )
                previous = data["grid"], c
            rows.append(data)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("controls", "fit", "all"), default="controls")
    p.add_argument("--split", type=Path, default=ROOT / "data/metadata/g7_split.json")
    args = p.parse_args()
    out = ROOT / "reports/g7_reference"
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "controls":
        rows = verify_controls()
    else:
        if (
            args.stage == "all"
            and not (ROOT / "reports/g7_models/native/evaluation.json").exists()
        ):
            raise ValueError(
                "Wait for final sealed evaluation before inspecting the new test population"
            )
        split = args.split
        if args.stage == "all":
            seal = document(ROOT / "reports/g7_models/native/selection.json")
            split = selected_split(seal, split)
        rows = []
        for r in document(split)["rows"]:
            if args.stage == "fit" and r["split"] not in ("train", "dev"):
                continue
            path = ROOT / "artifacts/g7_reference/labels" / r["id"]
            result = document(path / "result.json")
            info = {
                "sample_id": r["id"],
                "group_id": r["group_id"],
                "split": r["split"],
                "status": result["status"],
                "process_s": result["process_wall_s"],
            }
            if result["status"] == "passed":
                case = read_case(r, path)
                info.update(
                    Q=case.flux,
                    drop=FIX.drop(case.pressure),
                    R=FIX.drop(case.pressure) / case.flux,
                    fields_sha256=result["fields_sha256"],
                )
            rows.append(info)
    report = {
        "stage": args.stage,
        "rows": rows,
        "script_sha256_lf": digest(__file__, text=True),
    }
    (out / ("independent_" + args.stage + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(args.stage, len(rows), "records")


if __name__ == "__main__":
    main()
