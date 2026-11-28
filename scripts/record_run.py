"""Import completed local training histories into MLflow SQLite and Parquet."""

import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient


def record(folder, root):
    config = json.loads((folder / "config.json").read_text())
    histories = {
        p.parent.name: json.loads(p.read_text()) for p in sorted(folder.glob("*/history.json"))
    }
    expected = {f"{m}-{s}" for m in config.get("models", list("ABC")) for s in config["seeds"]}
    if set(histories) != expected or any(
        h[-1]["epoch"] != config["epochs"] for h in histories.values()
    ):
        raise ValueError(f"Incomplete run {folder}")
    tracking = root / "artifacts/tracking"
    tracking.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (tracking / "runs.db").as_posix())
    client = MlflowClient()
    experiment = client.get_experiment_by_name("Smooth and Rough field trials")
    if experiment:
        eid = experiment.experiment_id
    else:
        eid = client.create_experiment(
            "Smooth and Rough field trials", artifact_location=tracking.as_uri()
        )
    for member, history in histories.items():
        source = folder.name + "/" + member
        found = client.search_runs(
            [eid], filter_string=f"tags.source = '{source}' AND attributes.status = 'FINISHED'"
        )
        if found:
            continue
        with mlflow.start_run(
            experiment_id=eid, run_name=member, tags={"source": source, "commit": config["code"]}
        ):
            mlflow.log_params(
                {
                    k: config[k]
                    for k in ("dataset", "train", "validation", "epochs", "batch", "lr", "dtype")
                }
            )
            mlflow.log_params(
                {
                    "variant": member.split("-")[0],
                    "seed": member.split("-")[1],
                    "training_rows": len(config["train_rows"]),
                }
            )
            mlflow.log_dict(config, "config.json")
            for row in history:
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
            mlflow.set_tag(
                "checkpoint_relative_path", str((folder / member / "best.pt").relative_to(root))
            )
    frame = pd.DataFrame([dict(member=member, **row) for member, h in histories.items() for row in h])
    frame.to_parquet(folder / "metrics.parquet", index=False)
    target = root / "reports/runs"
    target.mkdir(exist_ok=True)
    (target / (folder.name + ".json")).write_text(
        json.dumps({"config": config, "histories": histories}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name in args.runs:
        record(root / "artifacts" / name, root)
