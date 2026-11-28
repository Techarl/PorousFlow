"""Index the completed Sprint 3 runs and evaluate each final predictor on the same GPU."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from record_run import record
from smoke import ROOT

ART = ROOT / "artifacts"
PORTABLE = ROOT / "reports/runs"


def load(path):
    return json.loads(path.read_text())


def publish(run, tables=False):
    src = ART / run
    dest = PORTABLE / f"{run}.json"
    if dest.exists() and load(dest) != load(src / "result.json"):
        raise ValueError(f"Archived run differs: {run}")
    if not dest.exists():
        shutil.copyfile(src / "result.json", dest)
    if tables:
        dest = PORTABLE / run
        dest.mkdir(exist_ok=True)
        for p in src.glob("*.parquet"):
            target = dest / p.name
            if target.exists() and target.read_bytes() != p.read_bytes():
                raise ValueError(f"Archived predictions differ: {target}")
            if not target.exists():
                shutil.copyfile(p, target)


def track_result(run):
    data = load(ART / run / "result.json")
    loc = ART / "tracking"
    mlflow.set_tracking_uri("sqlite:///" + (loc / "runs.db").as_posix())
    client = MlflowClient()
    exp = client.get_experiment_by_name("Scientific validation diagnostics")
    eid = (
        exp.experiment_id
        if exp
        else client.create_experiment(
            "Scientific validation diagnostics", artifact_location=loc.as_uri()
        )
    )
    if client.search_runs(
        [eid], filter_string=f"tags.source = '{run}' AND attributes.status = 'FINISHED'"
    ):
        return
    cfg = data.get("config", {})
    with mlflow.start_run(
        experiment_id=eid,
        run_name=run,
        tags={"source": run, "commit": data.get("code", cfg.get("code", ""))},
    ):
        mlflow.log_dict(data, "result.json")
        if run.startswith("physical-"):
            mlflow.log_params(
                {k: data[k] for k in ("dataset", "device", "upstream", "sha256")}
            )
            for model, values in data["models"].items():
                prefix = model.replace(" + ", "_").replace(" ", "_")
                mlflow.log_param(prefix + "_member", values["member"])
                mlflow.log_metrics(
                    {
                        prefix + "_" + k: v
                        for k, v in values.items()
                        if isinstance(v, (float, int))
                    }
                )
        if "pool_seed" in cfg:
            mlflow.log_param("pool_seed", cfg["pool_seed"])
        if run.startswith("acquisition-"):
            for method, rounds in data["results"].items():
                for row in rounds:
                    mlflow.log_metrics(
                        {f"{method}_{k}": v for k, v in row["scores"].items()},
                        step=len(row["rows"]),
                    )
        if "stats" in data:
            for label, res in data["stats"].items():
                mlflow.log_metric(label + "_ensemble_rmse", res["ensemble_rmse"])
        mlflow.set_tag("source_checkpoint_run", data.get("source", run))


def collect(queue, official_c, official_u):
    jobs = load(queue / "jobs.json")
    manifest = queue / "analysis.json"
    done = load(manifest) if manifest.exists() else {}

    def measured(name, script, *args):
        if name not in done:
            result = subprocess.check_output(
                [sys.executable, str(ROOT / "scripts" / script), *args],
                cwd=ROOT,
                text=True,
            )
            folder = Path(result.strip().splitlines()[-1])
            if not (folder / "result.json").is_file():
                raise RuntimeError(result[-2000:])
            done[name] = folder.name
            temp = manifest.with_suffix(".tmp")
            temp.write_text(json.dumps(done, indent=2))
            temp.replace(manifest)
        publish(done[name], tables=True)
        track_result(done[name])
        print(name, done[name], flush=True)

    for run in [official_c, official_u, *jobs.values()]:
        if run.startswith("decoder-"):
            if not (PORTABLE / f"{run}.json").exists():
                record(ART / run, ROOT)
        else:
            publish(run)
            track_result(run)
    track_result("acquisition-7db2c90c7e")
    track_result("reconcile-e42bb502f4")
    specs = ["decoder-6e6e0825cc/C-42", "decoder-86d63854b5/U-42"]
    specs += [
        f"{run}/{key}-{seed}"
        for run, key in ((official_c, "C"), (official_u, "U"))
        for seed in (43, 44)
    ]
    specs.extend(
        [
            jobs["matched"] + "/M-42",
            jobs["compact"] + "/C-42",
            jobs["coordinates"] + "/X-42",
        ]
    )
    measured("official_evaluation", "evaluate_models.py", *specs)
    for split in (4401, 4402, 4403):
        for variant in ("C", "U"):
            run = (
                "decoder-61f26b9e23"
                if (split, variant) == (4401, "C")
                else jobs[f"group-{split}"]
            )
            measured(
                f"{split}-{variant}",
                "validation_diagnostics.py",
                "group",
                run,
                "--protocol",
                variant,
            )
    for protocol, run in [("C", "decoder-32ac26ba86"), ("U", "decoder-a3b6ffde2a")]:
        measured(
            f"official-{protocol}",
            "validation_diagnostics.py",
            "group",
            run,
            "--protocol",
            protocol,
        )
    for seed in (901, 902, 903):
        run = "acquisition-7db2c90c7e" if seed == 901 else jobs[f"pool-{seed}"]
        measured(f"pool-{seed}", "validation_diagnostics.py", "pool", run)
    index = {
        "official": {"C": official_c, "U": official_u},
        "jobs": jobs,
        "analysis": done,
    }
    (ROOT / "reports/sprint3_index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue", type=Path)
    p.add_argument("official_c")
    p.add_argument("official_u")
    args = p.parse_args()
    collect(args.queue, args.official_c, args.official_u)
