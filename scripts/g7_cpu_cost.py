"""Time geometry-to-readout inference and compare with recorded single-threaded CPU solves."""

import json
import platform
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from g7_models import Predictor
from g7_native_data import FIX, ROOT, digest, document, selected_split


def elapsed(start):
    return time.perf_counter() - start


def main():
    report = ROOT / "reports/g7_models/native"
    selection = document(report / "selection.json")
    split = selected_split(selection, "data/metadata/g7_split.json")
    registered = {row["sample_id"]: row for row in document(split)["rows"]}
    ids = selection["dev_ids"]
    rows, totals = [], []
    for recipe in ("fill_drop", "sdf_drop", "fill_mixed", "cnn_drop"):
        start = time.perf_counter()
        models = []
        for m in sorted(selection["members"], key=lambda v: v["seed"]):
            if m["recipe"] != recipe:
                continue
            path = ROOT / m["checkpoint"]
            if digest(path) != m["weights_sha256"]:
                raise ValueError("Changed weights")
            ck = torch.load(path, map_location="cpu", weights_only=True)
            net = Predictor(recipe, ck["height"]).cpu().eval()
            net.load_state_dict(ck["state"])
            models.append((net, ck["scale"]))
        setup = elapsed(start)
        if len(models) != 3:
            raise ValueError("Expected matched three-member panel")
        start = time.perf_counter()
        with torch.inference_mode():
            for key in ids:
                r = registered[key]
                # Include local mask checksum/I/O, padding, SDF, all forwards and tap reductions.
                t = time.perf_counter()
                mask = ROOT / r["mask_path"]
                if digest(mask) != r["mask_sha256"]:
                    raise ValueError("Changed input geometry")
                solid = np.pad(np.load(mask, allow_pickle=False), ((16, 16), (0, 0)))
                x = models[0][0].fix.features(solid).unsqueeze(0)
                prep = elapsed(t)
                fields = []
                for net, scale in models:
                    fields.append((net(x) * scale)[0].numpy())
                    if len(fields) == 1:
                        one_drop = FIX.drop(fields[0])
                        single = elapsed(t)
                ensemble_drop = FIX.drop(np.mean(fields, axis=0, dtype="f8"))
                dt = elapsed(t)
                solver = document(
                    ROOT / "artifacts/g7_reference/labels" / key / "result.json"
                )["process_wall_s"]
                rows.append(
                    dict(
                        sample_id=key,
                        recipe=recipe,
                        prepare_s=prep,
                        single_s=single,
                        ensemble_s=dt,
                        solver_s=solver,
                        single_drop=one_drop,
                        ensemble_drop=ensemble_drop,
                    )
                )
        clock = elapsed(start)
        actual = rows[-len(ids) :]
        solver_sum = sum(v["solver_s"] for v in actual)
        totals.append(
            dict(
                recipe=recipe,
                cases=len(actual),
                load_weights_s=setup,
                measured_loop_s=clock,
                cold_three_member_batch_s=setup + clock,
                three_member_batch_time_ratio=solver_sum / (setup + clock),
                solver_sum_s=solver_sum,
                median_single_s=float(np.median([v["single_s"] for v in actual])),
                median_ensemble_s=float(np.median([v["ensemble_s"] for v in actual])),
            )
        )
    output = dict(
        hardware=platform.processor(),
        torch=str(torch.__version__),
        num_threads=torch.get_num_threads(),
        scope="Single CPU inference thread on the same local workstation as one-thread reference workers. "
        "Each solver value includes worker setup. Batched totals load all three models once, then "
        "include serial per-case input preparation and readouts. OS process creation, output export "
        "and network are excluded. Timings use accepted development cases and can vary with load.",
        totals=totals,
        rows=rows,
    )
    out = ROOT / "reports/g7_results/native/cpu_cost.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print([(r["recipe"], round(r["three_member_batch_time_ratio"], 2)) for r in totals])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
