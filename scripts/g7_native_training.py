"""Stage native adequacy, nested-data decisions and final matched fits without opening test fields."""

import argparse
import json
from pathlib import Path

import torch

from g6_models import ROOT, json_save, text_sha
from g7_gpu import gpu_job
from g7_learning_curve import save_curve
from g7_models import RECIPES
from g7_train import train_member
from g7_training_data import compact, locations, read


def read_result(path):
    return json.loads(path.read_bytes())


def summarize(m):
    return {k: v for k, v in m.items() if k != "trace"}


def fit(tr, dv, recipe, seed, steps, split, role):
    return train_member(
        "native",
        tr,
        dv,
        recipe,
        seed,
        steps,
        f"{role}-{len(tr.records)}-{recipe}-{seed}-{steps}",
        8,
        split_path=split,
    )


def adequacy(tr, dev, source, dest):
    screens = []
    for steps in (800, 1600, 3200):
        if steps == 3200 and not improved(screens[-2], screens[-1]):
            break
        m = fit(tr, dev, "fill_drop", 42, steps, source, "screen")
        screens.append(m)
        print(
            "Native cost for",
            steps,
            "updates:",
            m["wall_seconds"],
            "seconds. 18 full fits at this cost use",
            round(18 * m["wall_seconds"] / 3600, 3),
            "GPU h.",
            flush=True,
        )
    chosen = screens[0]
    for m in screens[1:]:
        if improved(chosen, m):
            chosen = m
    json_save(
        dest / "schedule.json",
        {
            "screens": list(map(summarize, screens)),
            "chosen": summarize(chosen),
            "screen_split_sha": text_sha(source),
        },
    )


def improved(a, b):
    x, y = a["metrics"]["dev"], b["metrics"]["dev"]
    return (
        y["balanced"] <= 0.97 * x["balanced"] and y["absolute"] <= 1.10 * x["absolute"]
    )


def nested_curve(tr, dev, source, dest, schedule):
    nvals = read_result(source)["nested_train_sizes"]
    members = []
    for n in nvals:
        # The source ranks were fixed without reference labels. Include all passed observations
        # of this prefix; do not fill a failed label with a new geometry.
        sub = compact(
            tr, [i for i, r in enumerate(tr.records) if r["prefix_rank"] <= n]
        )
        m = fit(
            sub, dev, "fill_mixed", 42, schedule["chosen"]["steps"], source, "curve"
        )
        members.append(m)
    result = save_curve("native", members, tr, dev, "base_curve")
    json_save(
        dest / "curve_members.json",
        {
            "base_split_sha": text_sha(source),
            "members": list(map(summarize, members)),
            "trigger": result["trigger"],
        },
    )


def expansion(tr, dev, source, dest, schedule, base):
    registered = read_result(dest / "curve_members.json")
    if not registered["trigger"]:
        raise ValueError("Base learning curve did not trigger expansion")
    members = registered["members"]
    base_train = read("native", {"train"}, split_path=base)
    if {r["sample_id"] for r in base_train.records} - {
        r["sample_id"] for r in tr.records
    }:
        raise ValueError("Expanded panel lost a base training example")
    model = fit(
        tr, dev, "fill_mixed", 42, schedule["chosen"]["steps"], source, "expanded"
    )
    previous = dest / "expansion_members.json"
    extra = read_result(previous)["members"] if previous.exists() else []
    extra = [m for m in extra if m["train_n"] != model["train_n"]]
    if extra and len(tr.records) < max(m["train_n"] for m in extra):
        raise ValueError("Expansion count regression")
    extra.append(summarize(model))
    result = save_curve(
        "native",
        [*members, *extra],
        base_train,
        dev,
        f"expanded_curve_{len(tr.records)}",
    )
    json_save(
        previous,
        {
            "members": extra,
            "trigger": result["trigger"],
            "expanded_split_sha": text_sha(source),
        },
    )


def panel(tr, dev, source, dest, base, schedule):
    registered = read_result(dest / "curve_members.json")
    expanded = (
        read_result(dest / "expansion_members.json")
        if (dest / "expansion_members.json").exists()
        else {"members": []}
    )
    if expanded["members"] and expanded["expanded_split_sha"] != text_sha(source):
        raise ValueError("Latest expanded set required")
    finish = schedule["chosen"]["steps"]
    candidates = [*registered["members"], *expanded["members"], schedule["chosen"]]
    members = []
    for seed in (42, 43, 44):
        for recipe in RECIPES:
            existing = next(
                (
                    m
                    for m in candidates
                    if m["recipe"] == recipe
                    and m["steps"] == finish
                    and m["seed"] == seed
                    and m["train_n"] == len(tr.records)
                    and read_result(
                        (ROOT / m["checkpoint"]).with_name("contract.json")
                    )["split"]
                    == text_sha(source)
                ),
                None,
            )
            m = existing or fit(tr, dev, recipe, seed, finish, source, "panel")
            members.append(summarize(m))
    for seed in (42, 43, 44):
        if (
            len(
                {
                    m["initial_sha256"]
                    for m in members
                    if m["seed"] == seed and m["recipe"] != "cnn_drop"
                }
            )
            != 1
        ):
            raise ValueError("Different FNO initial weights")
    json_save(
        dest / "selection.json",
        {
            "domain": "native",
            "split_sha256": text_sha(source),
            "split_path": source.relative_to(ROOT).as_posix(),
            "updates": finish,
            "members": members,
            "heldout_labels_opened": 0,
            "train_ids": [r["sample_id"] for r in tr.records],
            "dev_ids": [r["sample_id"] for r in dev.records],
            "learning_curve": registered["members"],
            "expansion": expanded["members"],
            "adequacy": schedule["screens"],
        },
    )


def main(stage, source=None):
    if (
        read_result(ROOT / "reports/g7_reference_qualification.json")["qualified"]
        is not True
    ):
        raise ValueError("Numerical qualification required")
    _, dest, base = locations("native")
    source = base if source is None else source.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    if stage in ("schedule", "curve") and source != base:
        raise ValueError("Base stage expects original reserved training rows")
    tr, dev = [read("native", {role}, split_path=source) for role in ("train", "dev")]
    if stage == "schedule":
        adequacy(tr, dev, base, dest)
        return
    schedule = read_result(dest / "schedule.json")
    if schedule["screen_split_sha"] != text_sha(base):
        raise ValueError("Base split changed")
    if stage == "curve":
        nested_curve(tr, dev, base, dest, schedule)
    elif stage == "expansion":
        expansion(tr, dev, source, dest, schedule, base)
    else:
        panel(tr, dev, source, dest, base, schedule)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["schedule", "curve", "expansion", "panel"])
    cli.add_argument("--split", type=Path)
    args = cli.parse_args()
    with gpu_job("native-" + args.stage):
        main(args.stage, args.split)
