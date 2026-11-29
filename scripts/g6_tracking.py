"""Register sealed results in the existing local MLflow experiment viewer."""

import json

import mlflow
import pandas as pd
from g6_models import REPORT, ROOT, sha, text_sha
from mlflow import MlflowClient


def main():
    path = REPORT / "selection.json"
    seal = json.loads(path.read_bytes())
    digest = text_sha(path)
    table = pd.read_csv(ROOT / "reports/g6_study/per_seed.csv")
    logs = ROOT / "artifacts/tracking"
    logs.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (logs / "runs.db").as_posix())
    client = MlflowClient()
    name = "Unified 2D pressure, fixed-grid generalization"
    exp = client.get_experiment_by_name(name)
    eid = (
        exp.experiment_id
        if exp
        else client.create_experiment(name, artifact_location=logs.as_uri())
    )
    members = [*seal["screening_runs"], *seal["members"]]
    stored = []
    for rec in members:
        checkpoint = ROOT / rec["checkpoint"]
        if sha(checkpoint) != rec["weights_sha256"]:
            raise ValueError(f"Changed selection: {checkpoint}")
        source = "g6/" + checkpoint.parent.name
        found = client.search_runs(
            [eid],
            filter_string=(
                f"tags.source = '{source}' AND tags.selection_digest = '{digest}' AND attributes.status = 'FINISHED'"
            ),
        )
        if found:
            stored.append(found[0].info.run_id)
            continue
        tags = {
            "source": source,
            "selection_digest": digest,
            "checkpoint_relative_path": rec["checkpoint"],
            "weights_sha256": rec["weights_sha256"],
            "purpose": "retrospective import of measured results",
        }
        if rec.get("code_commit") or rec.get("git_commit"):
            tags["commit"] = rec.get("code_commit", rec.get("git_commit"))
        with mlflow.start_run(
            experiment_id=eid, run_name=checkpoint.parent.name, tags=tags
        ) as run:
            mlflow.log_params(
                {
                    k: rec[k]
                    for k in (
                        "model",
                        "seed",
                        "lr",
                        "epochs_run",
                        "epoch",
                        "parameters",
                    )
                    if k in rec
                }
            )
            mlflow.log_metrics(
                {
                    k: float(rec[k])
                    for k in ("dev_score", "seconds", "peak_allocated_bytes")
                    if k in rec
                }
            )
            for row in rec.get("trace", []):
                mlflow.log_metrics(
                    {k: float(v) for k, v in row.items() if k != "epoch"},
                    step=row["epoch"],
                )
            if rec in seal["members"]:
                for _, row in table[
                    (table.model == rec["model"]) & (table.seed == rec["seed"])
                ].iterrows():
                    prefix = str(row.population).replace("/", ".")
                    for k in ("core_rmse", "drop_mae", "drop_bias", "p90_abs_drop"):
                        if pd.notna(row[k]):
                            mlflow.log_metric(f"{prefix}.{k}", float(row[k]))
            stored.append(run.info.run_id)
    print(f"Verified {len(stored)} completed records in the local MLflow study")


if __name__ == "__main__":
    main()
