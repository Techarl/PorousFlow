"""Search all D4 pairs for >= 0.90 fractional-pore intersection over union."""

import h5py
import numpy as np
from scipy.spatial.distance import cdist

LIMIT = 0.90


def similarities(distance, total):
    return (total - distance) / (total + distance)


def find_pairs(data, records):
    """Mass-preserving block averaging bounds the pixelwise L1 distance from below."""
    fields = [None] * len(records)
    for name in dict.fromkeys(r["file"] for r in records):
        with h5py.File(data / name) as h:
            for index, row in enumerate(records):
                if row["file"] == name:
                    fields[index] = 1 - h["input/fill"][row["row"], 0, 32:288]
    pore = np.asarray(fields)
    del fields
    count = len(pore)
    coarse = pore.reshape(count, 8, 32, 8, 32).mean((2, 4), dtype=float)
    fine = pore.reshape(count, 32, 8, 32, 8).mean((2, 4), dtype=float)
    mass = coarse.sum((1, 2))
    total = mass[:, None] + mass[None, :]
    eligible = np.triu(np.ones((count, count), dtype=bool), k=1)
    edges = {}
    coarse_checks = mids = 0
    for k in range(4):
        for flip in (False, True):

            def transformed(a, k=k, flip=flip):
                rotated = np.rot90(a, k, axes=(-2, -1))
                return rotated[..., ::-1] if flip else rotated

            current = transformed(coarse)
            dist = cdist(
                coarse.reshape(count, -1),
                current.reshape(count, -1),
                metric="cityblock",
            )
            candidates = np.argwhere(
                eligible & (similarities(dist, total) >= LIMIT - 1e-10)
            )
            coarse_checks += len(candidates)
            current = transformed(fine)
            for i, j in candidates:
                d = np.abs(fine[i] - current[j]).sum() / 16
                if similarities(d, total[i, j]) < LIMIT - 1e-10:
                    continue
                mids += 1
                right = transformed(pore[j])
                d = np.abs(pore[i] - right).sum(dtype=float) / (32 * 32)
                score = similarities(d, total[i, j])
                if score >= LIMIT:
                    key = (int(i), int(j))
                    if key not in edges or edges[key]["soft_pore_iou"] < score:
                        edges[key] = {
                            "left_index": int(i),
                            "right_index": int(j),
                            "left_file": records[i]["file"],
                            "left_row": records[i]["row"],
                            "right_file": records[j]["file"],
                            "right_row": records[j]["row"],
                            "right_rotations": k,
                            "right_reflected": flip,
                            "soft_pore_iou": score,
                        }
    result = {
        "minimum_soft_pore_iou": LIMIT,
        "rows": count,
        "unordered_pairs": count * (count - 1) // 2,
        "comparisons_at_8_by_8": 8 * count * (count - 1) // 2,
        "comparisons_at_32_by_32": coarse_checks,
        "comparisons_at_256_by_256": mids,
        "pairs_passing": list(edges.values()),
    }
    return result
