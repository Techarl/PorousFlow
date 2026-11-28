"""Create a Smooth-only diagnostic holdout inside the official training file."""

import argparse
import json

import h5py
import numpy as np
from audit import invariant_hash
from smoke import ROOT


def make_split(path, seed=4401):
    with h5py.File(path, "r") as f:
        names = f["name"].asstr()[:]
        parents = list(range(len(names)))
        first = {}

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for i, name in enumerate(names):
            field = f["input/fill"][i, 0]
            core = field[32:-32]
            keys = [
                ("id", int(name.split("_")[2])),
                ("grid", invariant_hash(field)),
                ("core", invariant_hash(core)),
                ("threshold", invariant_hash(core >= 0.5)),
            ]
            for key in keys:
                j = first.setdefault(key, i)
                parents[root(i)] = root(j)
        groups = {}
        for i in range(len(names)):
            groups.setdefault(root(i), []).append(i)
        ordered = sorted(groups.values(), key=lambda g: min(names[i] for i in g))
        indices = np.random.default_rng(seed).permutation(len(ordered))[:100]
        held = sorted(i for j in indices for i in ordered[j])
        selected = set(held)
        training = [i for i in range(len(names)) if i not in selected]
        assert all(set(g).issubset(selected) or selected.isdisjoint(g) for g in ordered)
        assert len(training) + len(held) == len(names)
    return {
        "source": path.name,
        "seed": seed,
        "groups": len(ordered),
        "heldout_groups": len(indices),
        "train_rows": training,
        "heldout_rows": held,
        "multirow_groups": [g for g in ordered if len(g) > 1],
        "split_rule": "transitive closure by numeric ID, dihedral full grid, center core or thresholded core",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4401)
    seed = parser.parse_args().seed
    result = make_split(ROOT / "data/raw/smooth_train_2D.h5", seed)
    out = ROOT / "data/metadata/smooth_group_split.json"
    if seed != 4401:
        out = out.with_stem(f"{out.stem}_{seed}")
    serialized = json.dumps(result, indent=2) + "\n"
    if out.exists() and out.read_text() != serialized:
        raise ValueError("Existing split differs")
    if not out.exists():
        out.write_text(serialized)
    print(
        result["groups"],
        len(result["train_rows"]),
        len(result["heldout_rows"]),
        result["multirow_groups"],
    )
