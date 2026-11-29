"""Record v1 and prespecified dimensional v2 on the prospective RSPM1 device run."""

from unittest.mock import patch

import g7_kinetic_gpu_extension_worker as v1
import g7_trt_v2_comparison as v2
import numpy as np


def prospective(out, stage):
    if stage != "h256-rspm-v2":
        raise ValueError("Only the enrolled prospective H256 stage is allowed")
    original_setup = v1.base.gpu_setup
    orig_read = v1.read

    def read_spec(p):
        data = orig_read(p)
        if p == v1.REGISTER:
            return {**data, "h256": {**data["h256"], "id": v2.CONFIG["prospective_id"]}}
        return data

    def observed_setup(solid, speed):
        sc = original_setup(solid, speed)
        rho = np.asarray(sc.density[:, :]).squeeze()
        # At this point the source-assigned host macroscopic state initializes the PDFs.
        # This is the exact density array that the frozen monitor reads at step zero.
        a, b = (slice(i * 8, j * 8) for i, j in v1.base.k.P["taps_x"])
        lor, hir = rho[a], rho[b]
        pressure = (rho - 1) / 3
        gauge = pressure[b].mean()
        q = np.where(~solid, pressure - gauge, 0)
        if not sc.time_steps_run == 0 or solid[a].any() or solid[b].any():
            raise ValueError("Unexpected native initial state or core in tap buffers")
        v1.base.k.base.save(
            out / "initial_taps.json",
            {
                "step": 0,
                "upstream_rho_range": [float(lor.min()), float(lor.max())],
                "downstream_rho_range": [float(hir.min()), float(hir.max())],
                "upstream_pressure": float(pressure[a].mean()),
                "downstream_pressure": float(gauge),
                "drop": float(q[a].mean() - q[b].mean()),
            },
        )
        return sc

    with (
        patch.object(v1, "read", read_spec),
        patch.object(v1.base, "gpu_setup", observed_setup),
    ):
        v1.h256(out)
    recorded = out / "comparison_v1.json"
    (out / "comparison.json").rename(recorded)
    report = v2.audit(
        v1.CPU / v2.CONFIG["prospective_id"] / "H256", out, recorded, True
    )
    v1.base.k.base.save(out / "comparison.json", report)
    return report["passed"]


if __name__ == "__main__":
    with patch.object(v1, "solve_third", prospective):
        raise SystemExit(v1.main())
