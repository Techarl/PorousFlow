"""Exercise batch export, CPU checkpoint replay and the registered Streamlit page."""

import io
import json
import time

import h5py
import numpy as np
from g6_export import StudyExport
from g6_models import REPORT, ROOT, sha
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits


def main():
    start = time.perf_counter()
    seal = json.loads((REPORT / "selection.json").read_bytes())
    checks = []
    for spec in seal["members"]:
        job = StudyExport(spec["model"], spec["seed"])
        key = min(job.rows[job.rows.split == "dev"].sample_id)
        case = job.case(key)
        live = job.verify_live(key)
        scale = max(abs(case["reference_drop"]), np.max(abs(case["prediction"])), 1e-15)
        difference = live["max_abs_difference"] / scale
        if difference > 1.0e-4:
            raise ValueError(
                f"CPU/export disagreement for {spec['model']}-{spec['seed']}: {difference}"
            )
        checks.append(
            {
                "model": spec["model"],
                "seed": spec["seed"],
                "id": key,
                "checkpoint_sha256": spec["weights_sha256"],
                "cpu_max_abs": live["max_abs_difference"],
                "relative_to_case_scale": difference,
            }
        )
    batch = StudyExport("fno_fill_engineering", 42)
    rows = batch.rows[batch.rows.split == "test_family"]
    ids = rows.sample_id.tolist()
    raw = batch.hdf(ids)
    with h5py.File(io.BytesIO(raw)) as f:
        if f["sample_id"].asstr()[:].tolist() != ids:
            raise ValueError("Case order differs")
        for i, key in enumerate(ids):
            q = batch.case(key)
            for name in q:
                np.testing.assert_array_equal(f[name][i], q[name])
            np.testing.assert_allclose(
                q["predicted_drop"], rows.iloc[i].drop_pred, atol=1e-14
            )
    import torch

    torch.set_num_threads(2)
    page = AppTest.from_file(
        str(ROOT / "scripts/workbench.py"), default_timeout=60
    ).run()
    next(r for r in page.radio if r.label == "Workspace").set_value(
        "Geometry generalization"
    ).run()
    next(r for r in page.selectbox if r.label == "Evaluation population").set_value(
        "test_family"
    ).run()
    next(
        r for r in page.button if r.label == "Recompute this case on CPU"
    ).click().run()
    if page.error or page.exception or len(page.metric) != 4:
        raise RuntimeError(f"CPU replay page failed: {page.error}, {page.exception}")
    next(
        r for r in page.checkbox if r.label == "Prepare population fields"
    ).check().run()
    downloads = [a.label for a in page.get("download_button")]
    if page.error or page.exception or len(downloads) != 2:
        raise RuntimeError(f"Download page failed: {page.error}, {page.exception}")
    report = {
        "eval_sha256": sha(REPORT / "evaluation.json"),
        "members": checks,
        "cpu_cases": len(checks),
        "heldout_hdf5_cases": len(ids),
        "hdf5_bytes": len(raw),
        "ui_downloads": downloads,
        "saw_live_cpu_result": True,
        "seconds": time.perf_counter() - start,
    }
    dest = ROOT / "reports/g6_study/export_verification.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(len(checks), "CPU models;", len(ids), "HDF5 cases;", downloads)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
