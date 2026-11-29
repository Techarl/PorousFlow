"""Register same-grid geometry-projection controls independent of the resolution series."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from g7_reference_queue import OUT, ROOT, CONTROLS, read, save, mac


def main():
    rows = []
    for r in read(CONTROLS)["rows"]:
        native = np.load(ROOT / r["mask_path"])
        for n in (32, 64):
            b = 128 // n
            coarse = native.reshape(n, b, n, b).mean((1, 3)) >= 0.5
            l, _ = label(~coarse)
            spans = bool((set(l[0]) & set(l[-1])) - {0})
            sample = r["id"] + f"-projected{n}"
            path = OUT / "projection_inputs" / (sample + ".npy")
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                np.testing.assert_array_equal(np.load(path), coarse)
            else:
                np.save(path, coarse)
            rows.append(
                dict(
                    id=sample,
                    source_id=r["id"],
                    resolution=n,
                    face_spans=spans,
                    mask_path=path.relative_to(ROOT).as_posix(),
                    mask_sha256=mac.sha(path),
                )
            )
    save(
        ROOT / "data/metadata/g7_projection_controls.json",
        dict(common_flow_height_cells=256, rows=rows),
    )


if __name__ == "__main__":
    main()
