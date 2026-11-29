"""Exercise temporary CPU workers and a fake GPU meter. No project request is opened."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g7_side_job as side


@pytest.fixture
def example(tmp_path, monkeypatch):
    repo = tmp_path / "primary"
    tree = repo / ".worktrees" / "worker"
    inbox = tmp_path / "inbox"
    tree.mkdir(parents=True)
    inbox.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-C", str(tree), *args], check=True, stdout=subprocess.DEVNULL
        )

    git("init", "-q")
    (tree / ".gitignore").write_text("artifacts/\n", encoding="utf8")
    (tree / "worker.py").write_text(
        "import os,sys,subprocess,time\nfrom pathlib import Path\n"
        "d=Path('artifacts/results');d.mkdir(parents=True,exist_ok=True)\n"
        "if '--timeout' in sys.argv:\n"
        "    subprocess.Popen([sys.executable,'-c',\"import time;from pathlib import Path;time.sleep(3);Path('artifacts/survived').touch()\"])\n"
        "    time.sleep(20)\n"
        "if '--nested' in sys.argv:\n"
        "    from filelock import FileLock\n"
        "    with FileLock('artifacts/g7_models/gpu_jobs/gpu.lock',timeout=0): raise RuntimeError('nested meter acquired')\n"
        "(d/'value').write_text('ready')\nprint('guard',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)\n",
        encoding="utf8",
    )
    git("add", ".")
    git(
        "-c", "user.name=Mock", "-c", "user.email=mock@invalid", "commit", "-qm", "mock"
    )
    monkeypatch.setattr(side, "ROOT", repo)
    monkeypatch.setattr(side, "ARCHIVE", repo / "archive")
    monkeypatch.setattr(side, "INBOX", inbox)
    monkeypatch.setattr(side.g7_gpu, "JOBS", repo / "ledger")
    side.save(repo / "reports/g6_resources.json", {"gpu_job_wall_seconds": 10})
    side.save(
        repo / "data/metadata/g7_goal_budget.json",
        {"deadline_including_inter_goal_gap": "2099-12-01T12:00:00+08:00"},
    )

    @contextmanager
    def fake_meter(stage):
        start = time.time()
        p = side.g7_gpu.JOBS / (stage + "-mock.json")
        record = {
            "pid": os.getpid(),
            "status": "running",
            "stage": stage,
            "start": start,
            "allowance": 900,
        }
        side.save(p, record)
        try:
            yield
        finally:
            side.save(
                p, {**record, "status": "complete", "wall_seconds": time.time() - start}
            )

    monkeypatch.setattr(side.g7_gpu, "gpu_job", fake_meter)

    def setup(key="sample", **overrides):
        request = inbox / f"request_{key}.json"
        side.save(request, {"任务": "CPU fixture", "任意原始格式": [1, 2]})
        review = tmp_path / f"approval_{key}.json"
        side.save(
            review,
            {
                "request_sha256": side.sha(request),
                "worktree": str(tree),
                **side.tree_state(tree),
                "kind": "gpu",
                "unmetered_worker": True,
                "argv": ["python", "worker.py"],
                "estimated_seconds": 1,
                "hard_seconds": 15,
                "outputs": ["artifacts/results"],
                **overrides,
            },
        )
        return request, review, side.sha(review)

    return setup, repo, tree, inbox


def test_budget():
    assert side.admission(1, 2, 3, [], 0, 100)["side_remaining_s"] == 7200
    for rows, prior, reserve, wall in [
        ([{"stage": side.PREFIX + "old", "wall_seconds": 7195}], 0, 0, 100),
        ([], 28200, 300, 60000),
        ([], 0, 100, 102),
        ([{"status": "running", "stage": "main"}], 0, 0, 100),
    ]:
        with pytest.raises(side.Timeout):
            side.admission(1, 2, reserve, rows, prior, wall)


@pytest.mark.skipif(os.name != "nt", reason="Uses Windows suspended-child Job Objects")
def test_dispatch_replay_and_defer(example):
    setup, root, _tree, inbox = example
    args = setup()
    r = side.dispatch(*args, 30)
    assert r["status"] == "complete", r
    assert r["product_bytes"] == 5 and r["gpu_wall_seconds"] > 0 and r["exit_code"] == 0
    assert (
        r
        == side.get(inbox / "receipt_sample.json")
        == side.get(root / "archive/receipt_sample.json")
    )
    assert side.dispatch(*args, 30) == r
    assert len(list((root / "ledger").glob("*.json"))) == 1
    solver = side.dispatch(*setup("solver", kind="cpu_solver"), 0)
    assert solver["status"] == "deferred" and not solver["dispatched"]
    qa = side.dispatch(*setup("qa", kind="cpu_qa"), 0)
    assert (
        qa["status"] == "complete"
        and qa["gpu_wall_seconds"] == 0
        and qa["product_bytes"] == 0
    )
    assert "guard -1" in (inbox / "log_qa.txt").read_text()


@pytest.mark.skipif(os.name != "nt", reason="Uses Windows suspended-child Job Objects")
def test_timeout_tree_and_nested_meter(example):
    setup, _root, tree, inbox = example
    timed = side.dispatch(
        *setup("timed", argv=["python", "worker.py", "--timeout"], hard_seconds=1), 0
    )
    assert timed["status"] == "timeout" and timed["exit_code"] == 124, timed
    time.sleep(3)
    assert not (tree / "artifacts/survived").exists()
    nested = side.dispatch(
        *setup("nested", argv=["python", "worker.py", "--nested"]), 0
    )
    assert (
        nested["status"] == "failed"
        and "Timeout" in (inbox / "log_nested.txt").read_text()
    )
    assert not list((tree / "artifacts/g7_models/gpu_jobs").glob("*.json"))


def test_changed_worktree_and_budget(example):
    setup, _root, tree, _inbox = example
    args = setup()
    (tree / "worker.py").write_text("# changed")
    denied = side.dispatch(*args, 0)
    assert denied["status"] == "rejected" and not denied["dispatched"]
    denied = side.dispatch(*setup("too_big", hard_seconds=8000), 0)
    assert denied["status"] == "deferred" and not denied["dispatched"]


def test_rereview_and_ignored_entry(example):
    setup, _, tree, _ = example
    args = setup("edit", kind="cpu_solver")
    assert side.dispatch(*args, 0)["status"] == "deferred"
    ignored = tree / "artifacts" / "ignored.py"
    ignored.parent.mkdir(exist_ok=True)
    ignored.write_text("print('reviewed')", encoding="utf8")
    plan = {"kind": "cpu_qa", "argv": ["python", "artifacts/ignored.py"], "outputs": []}
    assert side.dispatch(*setup("edit", **plan), 0)["status"] == "rejected"
    args = setup(
        "edit", **plan, inputs_sha256={"artifacts/ignored.py": side.sha(ignored)}
    )
    with pytest.raises(ValueError, match="plan SHA"):
        side.dispatch(*args[:2], "0" * 64, 0)
    assert side.dispatch(*args, 0)["status"] == "complete"
    side.save(args[0], {"changed": 1})
    with pytest.raises(ValueError, match="request changed"):
        side.dispatch(*args, 0)


def test_transfer_receipt_recovery_and_output_integrity(example):
    setup, _, tree, inbox = example
    args = setup(
        "fetch",
        kind="cpu_qa",
        downloads=["artifacts/results/value"],
        transfer_counter={"path": "artifacts/fetch.json", "key": "actual.received"},
    )
    result = side.dispatch(*args, 0)
    assert result["status"] == "accounting_pending" and result["download_bytes"] is None
    assert result["product_bytes"] == 5
    # Fictional transport counters include unsuccessful reads, distinct from the 5-byte payload.
    side.save(tree / "artifacts/fetch.json", {"actual": {"received": 31}})
    done = side.dispatch(*args, 0)
    assert done["status"] == "complete" and done["download_bytes"] == 31
    assert done["product_bytes"] == 5 and done["log_sha256"] == result["log_sha256"]
    assert (inbox / "log_fetch.txt").read_text().count("guard") == 1
    (tree / "artifacts/results/value").write_text("changed")
    with pytest.raises(ValueError, match="outputs have changed"):
        side.dispatch(*args, 0)


def test_orphan_bound_is_separate_from_actual(example):
    setup, repo, _, _ = example
    args = setup("orphan")
    done = side.dispatch(*args, 0)
    meter = repo / done["meter_path"]
    rec = side.get(meter)
    rec.update(status="running", start=time.time() - 200)
    rec.pop("wall_seconds")
    side.save(meter, rec)
    done.pop("worker_status")
    done.update(status="running", exit_code=None)
    side.save(side.ARCHIVE / "receipt_orphan.json", done)
    result = side.dispatch(*args, 0)
    assert result["status"] == "interrupted"
    assert (
        result["gpu_wall_seconds"] is None and result["gpu_charge_upper_seconds"] == 25
    )
    assert side.get(meter)["wall_seconds_is_upper_bound"] is True
    assert side.dispatch(*args, 0) == result
