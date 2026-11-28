"""Execute bounded Sprint 3 training serially, preserving completed trials on restart."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from smoke import ROOT


def jobs():
    common = [
        "--seeds",
        "42",
        "--epochs",
        "50",
        "--rows",
        "798",
        "--batch",
        "4",
        "--lr",
        "0.0025",
        "--schedule",
        "thesis",
    ]
    yield (
        "smoke",
        [
            "decoder_trial.py",
            "--models",
            "M",
            "X",
            "--rows",
            "8",
            "--epochs",
            "1",
            "--seeds",
            "42",
            "--batch",
            "4",
        ],
    )
    for seed in (4401, 4402, 4403):
        suffix = "" if seed == 4401 else f"_{seed}"
        models = ["U"] if seed == 4401 else ["C", "U"]
        yield (
            f"group-{seed}",
            [
                "decoder_trial.py",
                "--split-manifest",
                f"data/metadata/smooth_group_split{suffix}.json",
                "--models",
                *models,
                "--epochs",
                "5",
                "--seeds",
                "42",
                "43",
            ],
        )
    for seed in (902, 903):
        yield f"pool-{seed}", ["acquisition.py", "--pool-seed", str(seed)]
    for name, protocol in (("matched", "M"), ("compact", "C"), ("coordinates", "X")):
        yield name, ["decoder_trial.py", "--models", protocol, *common]


def run(folder):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "jobs.json"
    completed = json.loads(manifest.read_text()) if manifest.exists() else {}
    for name, args in jobs():
        if name in completed:
            continue
        log = folder / f"{name}.log"
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / args[0]), *args[1:]]
        # The trainer verifies config/revision before loading an interrupted trial.
        if log.exists() and args[0] == "decoder_trial.py":
            prior = log.read_text().splitlines()
            if prior and Path(prior[0], "config.json").is_file():
                cmd.extend(["--resume", prior[0]])
        with log.open("a") as output:
            print("Running", name, flush=True)
            subprocess.run(
                cmd, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT, check=True
            )
        artifact = next(
            Path(line.split()[0])
            for line in reversed(log.read_text().splitlines())
            if line.startswith(str(ROOT / "artifacts"))
        )
        completed[name] = artifact.name
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(completed, indent=2))
        temp.replace(manifest)
        print(name, artifact.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
