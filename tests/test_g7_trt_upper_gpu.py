"""Use a temporary joint allocation; neither a real worker nor a device is opened."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g7_trt_upper_gpu as upper


def test_joint_order_and_explicit_resource_deferral(tmp_path, monkeypatch):
    cpu, gpu = tmp_path / "native_trt", tmp_path / "kinetic_gpu"
    monkeypatch.setattr(upper.ext, "CPU", cpu)
    monkeypatch.setattr(upper.ext, "GPU", gpu)
    monkeypatch.setattr(upper.confirmed, "known", dict)
    monkeypatch.setattr(upper.confirmed, "price", lambda *_: {"third_eligible": True})
    monkeypatch.setattr(
        upper,
        "funding",
        lambda *_: {
            "numerical_after_reserve_s": 90,
            "gpu_after_reserve_s": 300,
            "remaining_elapsed_s": 1000,
        },
    )
    plan = {
        "schema": "g7-trt-next-backends-v1",
        "selected_H": 512,
        "assignments": [
            {"backend": "gpu", "id": i, "reserve_s": 125, "expected_worker_s": 100}
            for i in ["first", "second"]
        ],
    }
    upper.save(cpu / "next_backend_assignment.json", plan)
    with pytest.raises(ValueError, match="Preceding"):
        upper.upper_plan("next", "second")
    assert upper.run("next", "first", 0, 0, True, False)
    assert not gpu.exists()
    row = upper.get(cpu / "next_gpu_deferrals.json")["rows"][0]
    assert (
        row["required_s"] == 135
        and row["available_s"] == 90
        and row["decision"] == "resource_reservation_exceeded"
    )
    assert upper.upper_plan("next", "second")[2] == "next-second-h512"
    with pytest.raises(ValueError, match="closed"):
        upper.run("next", "first", 0, 0, False, False)
    p = cpu / "second/H512"
    p.mkdir(parents=True)
    with pytest.raises(ValueError, match="CPU ownership"):
        upper.upper_plan("next", "second")
