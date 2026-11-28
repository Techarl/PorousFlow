"""Frozen seed-42 deployment candidates and the evaluations that describe them."""

import json

from smoke import ROOT

MODELS = {
    "Standard FNO": "decoder-6e6e0825cc/C-42",
    "Compact FNO": "decoder-b3f03600e6/C-42",
    "U-Net": "decoder-86d63854b5/U-42",
    "POD + MLP": "pod-175fea7f9e/POD",
}
PARAMETERS = [41949858, 531106, 116753, 41346]


def benchmark_rows():
    rows = []
    for (name, spec), params in zip(MODELS.items(), PARAMETERS, strict=True):
        pod = name == "POD + MLP"
        run = "evaluation-fa16b3587c" if pod else "evaluation-45075b0abb"
        data = json.loads((ROOT / "reports/runs" / (run + ".json")).read_text())
        s = next(
            r for r in data["results"] if r["artifact_dir"] + "/" + r["member"] == spec
        )
        rows.append(
            {
                "Model": name,
                "Field RMSE": s["rmse"],
                "Field MAE": s["mae"],
                "Parameters": params,
                "Latency (ms)": s["cuda_inference_ms"],
                "State (MiB)": s["inference_state_bytes"] / 2**20,
                "Epochs": 30 if pod else 50,
                "Member": spec,
                "Evaluation": run,
            }
        )
    return rows
