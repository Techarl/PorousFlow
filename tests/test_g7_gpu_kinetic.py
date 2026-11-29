"""Exercise CPU arrays and a simulated meter only; never construct an LBM scenario."""

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g7_kinetic_gpu_queue as queue
import g7_kinetic_gpu_worker as worker
import g7_kinetic_nvcc as native_compile


def test_mirrored_link_sampling():
    h, w = 8, 6
    shape = (h + 2, w + 2, 9)
    stencil = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ]
    bd = SimpleNamespace(
        _streaming_pattern="pull", stencil=stencil, _index_array_name="flags"
    )
    links = {}
    typ = [("x", "i4"), ("y", "i4"), ("dir", "i4")]
    for name, link in (
        ("UBB", (1, 2, 1)),
        ("FixedDensity", (h, 2, 2)),
        ("NoSlip", (2, 1, 3)),
    ):
        links[type(name, (), {"inner_or_boundary": True})()] = np.array(
            [link], dtype=typ
        )
    block = {
        "tmp": np.zeros(shape),
        "src": np.zeros(shape),
        "flags": SimpleNamespace(boundary_object_to_index_list=links),
    }
    block["tmp"][0, 2, 2] = 2e-9
    sc = SimpleNamespace(
        _tmp_arr_name="tmp",
        _pdf_arr_name="src",
        time_steps_run=1,
        _lbmKernels=[None],
        boundary_handling=bd,
        data_handling=SimpleNamespace(iterate=lambda **_: [block]),
        density=np.ones((h, w)),
        velocity=np.zeros((h, w, 2)),
    )
    f, m, ids = worker.sample(sc, np.zeros((h, w), bool), False)
    assert m["UBB"] == pytest.approx(2e-9) and m["flux"][0] == pytest.approx(2e-9)
    assert f["UBB_in"][0] == pytest.approx(2e-9)
    assert m["closure"] == pytest.approx(-2e-9) and f["near_wall"].shape == (2 * h, 9)
    assert ids["FixedDensity"].tolist() == [[h, 2, 2]]


def test_scheduler_meter_and_cached_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    jobs = tmp_path / "jobs"
    monkeypatch.setattr(queue.g7_gpu, "JOBS", jobs)
    monkeypatch.setattr(queue, "OUT", tmp_path / "reference" / "kinetic_gpu")
    monkeypatch.setattr(queue, "remaining", lambda: (900, 1800))

    @contextmanager
    def meter(stage):
        path = jobs / (stage + "-example.json")
        r = {
            "stage": stage,
            "pid": os.getpid(),
            "start": time.time(),
            "allowance": 600,
            "status": "running",
        }
        queue.save(path, r)
        try:
            yield
        finally:
            queue.save(
                path,
                {**r, "wall_seconds": time.time() - r["start"], "status": "complete"},
            )

    monkeypatch.setattr(queue.g7_gpu, "gpu_job", meter)
    invocations = []

    def fake(argv, tree, env, log, hard, started):
        assert 0 < hard <= 300 and Path(env["POROUSFLOW_KINETIC_GPU_METER"]).exists()
        invocations.append(argv[-2])
        started(1234)
        queue.save(
            Path(argv[-1]) / "comparison.json",
            {"passed": True, "cpu_process_wall_s": 60},
        )
        return 0, False

    monkeypatch.setattr(queue, "windows_worker", fake)
    with pytest.raises(ValueError, match="bridge required"):
        queue.dispatch("native", False, 10)
    with pytest.raises(ValueError, match="budget"):
        queue.dispatch("tiny", False, 900)
    for stage in ["tiny", "tiny", "native"]:
        assert queue.dispatch(stage, False, 10)
    assert invocations == ["tiny", "native"]
    r = queue.get(queue.OUT / "native" / "attempt-001/result.json")
    assert (
        r["process_wall_s"] > 0
        and r["exit_code"] == 0
        and r["meter_stage"] == "reference-kinetic-gpu-native"
    )


def test_native_compiler_command_and_binary_reuse(tmp_path, monkeypatch):
    """Mock native compiler and raw module. Use no compiler process or device."""
    import json
    from types import ModuleType

    include = tmp_path / "include with spaces"
    include.mkdir()
    (include / "gpu_defines.h").write_text("// dummy")
    module = ModuleType("pystencils.include")
    module.get_pystencils_include_path = lambda: str(include)
    monkeypatch.setitem(sys.modules, "pystencils.include", module)
    monkeypatch.setattr(
        native_compile,
        "toolchain",
        lambda _: (Path("fake-nvcc.exe"), {}, {"checked": "mock"}),
    )
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        Path(argv[-1]).write_bytes(b"mock-binary")
        return SimpleNamespace(returncode=0, check_returncode=lambda: None)

    monkeypatch.setattr(native_compile.subprocess, "run", fake_run)
    cp = SimpleNamespace(
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(compute_capability="86")),
        RawKernel=lambda *a, **kw: "ordinary-kernel",
        RawModule=lambda **kw: SimpleNamespace(get_function=lambda name: name),
    )
    src = '#include "gpu_defines.h"\n#include <cstdint>\n extern "C" __global__ void parity() {}\n'
    for n in [1, 2]:
        out = tmp_path / "tiny" / f"attempt-{n:03d}"
        out.mkdir(parents=True)
        with native_compile.compiler(cp, out):
            assert (
                cp.RawKernel(
                    src,
                    "parity",
                    jitify=True,
                    backend="nvrtc",
                    options=("-w", "-std=c++11", "-I" + str(include)),
                )
                == "parity"
            )
            assert cp.RawKernel("other()", "other") == "ordinary-kernel"
        (stored,) = out.glob("kernel-*.cu")
        assert stored.read_bytes() == src.encode()
        meta = json.loads(stored.with_suffix(".json").read_bytes())
        assert (
            meta["source_sha256"] == native_compile.digest(stored)
            and meta["returncode"] == 0
        )
        assert ("reused_from" in meta) == (n == 2)
    assert len(calls) == 1 and calls[0][1:3] == ["--cubin", "-arch=sm_86"]
