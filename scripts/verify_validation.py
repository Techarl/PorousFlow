"""Check paired budgets, manifests, saved checkpoints and independently evaluated metrics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
RUNS = ROOT / "reports/runs"


def read(path):
    return json.loads(path.read_text())


def verify(index):
    evaluation = read(RUNS / (index["analysis"]["official_evaluation"] + ".json"))
    reference = read(ART / "decoder-6e6e0825cc/config.json")
    comparisons = []
    for result in evaluation["results"]:
        run, key = result["artifact_dir"], result["member"]
        cfg = read(ART / run / "config.json")
        for prop in (
            "train",
            "train_rows",
            "validation",
            "validation_rows",
            "epochs",
            "schedule",
            "batch",
            "lr",
            "dtype",
            "clip_value",
            "decay",
        ):
            assert cfg[prop] == reference[prop], (run, prop)
        records = read(RUNS / (run + ".json"))["histories"][key]
        assert [r["epoch"] for r in records] == list(range(51))
        assert np.isclose(records[-1]["rmse"], result["rmse"], rtol=1e-5), (run, key)
        for filename in ("best.pt", "latest.pt"):
            assert (ART / run / key / filename).stat().st_size > 0
        comparisons.append((run, key))
    assert len(comparisons) == len(set(comparisons)) == 9
    for seed in (4401, 4402, 4403):
        suffix = "" if seed == 4401 else f"_{seed}"
        split = read(ROOT / f"data/metadata/smooth_group_split{suffix}.json")
        for model in ("C", "U"):
            diag = read(RUNS / (index["analysis"][f"{seed}-{model}"] + ".json"))
            assert diag["config"]["train_rows"] == split["train_rows"]
            assert diag["config"]["heldout_rows"] == split["heldout_rows"]
            assert diag["config"]["seeds"] == [42, 43]
            for pop, indices in (
                ("holdout", split["heldout_rows"]),
                ("official", list(range(100))),
            ):
                frame = pd.read_parquet(
                    RUNS / diag["artifact_dir"] / (pop + ".parquet")
                )
                assert frame.row.tolist() == indices
                assert np.isfinite(frame.select_dtypes("number")).all().all()
                for j, model_seed in enumerate((42, 43)):
                    measured = np.sqrt(frame[f"member{j}_mse"].mean())
                    if pop == "holdout":
                        source = read(RUNS / (diag["source"] + ".json"))
                        logged = source["histories"][f"{model}-{model_seed}"][-1][
                            "rmse"
                        ]
                        assert np.isclose(measured, logged, rtol=1e-5)
    pools = []
    for seed in (901, 902, 903):
        run = "acquisition-7db2c90c7e" if seed == 901 else index["jobs"][f"pool-{seed}"]
        data = read(RUNS / (run + ".json"))
        cfg = data["config"]
        assert cfg["pool_seed"] == seed and cfg["random_acquisition_seed"] == 902
        pool = cfg["pool"]
        assert len(set(pool)) == len(pool) == 256
        pools.append(frozenset(pool))
        for rounds in data["results"].values():
            prev = set()
            for n, r in zip((32, 64, 96), rounds, strict=True):
                acquired = set(r["rows"])
                assert len(acquired) == n and prev <= acquired <= set(pool)
                if not prev:
                    assert acquired == set(pool[:32])
                prev = acquired
    assert len(set(pools)) == 3
    print(
        "Validated 9 official checkpoints, 6 grouped fits x 2 populations and 3 acquisition pools."
    )


if __name__ == "__main__":
    verify(read(ROOT / "reports/sprint3_index.json"))
