"""Find pairs whose pore and solid IoU both reach 0.95 after a D4 transform."""

import numpy as np
from scipy.spatial.distance import cdist


def orient(arr, rotations, reflected):
    rot = np.rot90(arr, rotations, axes=(-2, -1))
    return rot[..., ::-1] if reflected else rot


def near_pairs(masks, is_synthetic, threshold=0.95):
    """Compare synthetic/synthetic and synthetic/external pairs before assignment.

    Coarse absolute mass differences bound the pixel symmetric difference from
    below. Each phase's IoU bound gives a necessary condition at every scale.
    """
    masks = np.asarray(masks, dtype=bool)
    n = len(masks)
    block_pixels = 16**2
    coarse = masks.reshape(n, 8, 16, 8, 16).sum(axis=(2, 4)).astype(float)
    solid = coarse.sum(axis=(1, 2))
    minority = np.minimum(solid, 128**2 - solid)
    indices = np.arange(n)
    pairs = {}
    for k in range(4):
        for flip in [False, True]:

            transformed = orient(coarse, k, flip).reshape(n, -1)
            pixels = orient(masks, k, flip)
            for offset in range(0, n, block_pixels):
                ix = indices[offset : offset + block_pixels]
                distance = cdist(
                    coarse[ix].reshape(len(ix), -1), transformed, "cityblock"
                )
                upper = (
                    np.minimum(minority[ix, None], minority[None, :])
                    * (1 - threshold)
                    / threshold
                )
                ii, jj = np.where(
                    (distance <= upper + 1e-8)
                    & (ix[:, None] < indices)
                    & (is_synthetic[ix, None] | is_synthetic[None, :])
                )
                for i, j in zip(ix[ii], jj):
                    diff = np.count_nonzero(masks[i] != pixels[j])
                    mass = solid[i] + solid[j]
                    ratios = [
                        (s - diff) / (s + diff) if s + diff else 1.0
                        for s in (mass, 2 * 128**2 - mass)
                    ]
                    score = min(ratios)
                    if score >= threshold and score > pairs.get((i, j), {}).get(
                        "min_iou", -1
                    ):
                        pairs[i, j] = {
                            "min_iou": score,
                            "rotations": k,
                            "reflected": flip,
                        }
    return pairs
