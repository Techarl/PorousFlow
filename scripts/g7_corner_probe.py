"""Measure single-step mass transport at an isolated zero-aperture corner in G6 TRT."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from s5b_run import ROOT, setup

OUT = ROOT / "artifacts/g7_reference/corner"


def worker():
    solid = np.ones((40, 32), bool)
    solid[:20, :16] = False
    solid[20:, 16:] = False
    observations = []
    for amplitude in (0.0, 1e-5):
        sc = setup(solid, 0.0)
        (block,) = sc.data_handling.iterate(ghost_layers=1)
        d = list(sc.boundary_handling.stencil).index((1, 1))
        block[sc._pdf_arr_name][20, 16, d] += amplitude
        sc.run(1)
        r = np.asarray(sc.density[:, :]).squeeze()
        observations.append((float(r[20, 16]), float(r[20:, 16:].sum())))
    observed = np.subtract(observations[1], observations[0])
    assert abs(observed[0] - 1e-5) < 1e-12 and abs(observed[1] - 1e-5) < 1e-12
    result = dict(
        test="After one TRT stream-collide step, difference from identical unperturbed run",
        connectivity_four=label(~solid)[1],
        connectivity_eight=label(~solid, np.ones((3, 3)))[1],
        source_xy=[19, 15],
        target_xy=[20, 16],
        added_post_collision_diagonal_population=1e-5,
        recipient_density_difference=observed[0],
        receiving_component_mass_difference=observed[1],
        continuum_shared_face_length=0,
    )
    (OUT / "observation.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        from filelock import FileLock

        with FileLock(str(OUT.parent / "queue.lock"), timeout=0):
            OUT.mkdir(parents=True, exist_ok=True)
            if not (OUT / "result.json").exists():
                t = time.perf_counter()
                env = {
                    **os.environ,
                    **dict.fromkeys(
                        ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"),
                        "1",
                    ),
                }
                with (OUT / "log.txt").open("w") as log:
                    p = subprocess.run(
                        [
                            str(ROOT / "artifacts/s4_solver/env/Scripts/python.exe"),
                            __file__,
                            "--worker",
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                (OUT / "result.json").write_text(
                    json.dumps(
                        dict(
                            status="passed" if p.returncode == 0 else "failed",
                            process_wall_s=time.perf_counter() - t,
                        )
                    ),
                    encoding="utf8",
                )
                raise SystemExit(p.returncode)
