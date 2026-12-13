"""Scheduler and HTTP API, with in-memory fake backends (no CLIs needed)."""

import base64

import pytest
from fastapi.testclient import TestClient

from gpupool import ledger, scheduler
from gpupool.backends import BACKENDS, BackendError, common
from gpupool.config import load_config


class FakeBackend:
    """Records submits; jobs finish when the test says so."""

    def __init__(self, fail_submit=False):
        self.fail_submit = fail_submit
        self.submitted = []
        self.finished = {}

    def submit(self, cfg, job_id, gpu, workdir, script, args, pip, hours):
        if self.fail_submit:
            raise BackendError("quota exceeded")
        self.submitted.append(job_id)
        return f"ref-{job_id}"

    def status(self, cfg, job):
        return self.finished.get(job["id"], "running")

    def logs(self, cfg, job, tail=100):
        return "fake log"

    def fetch(self, cfg, job, dest):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.txt").write_text(job["id"])
        return dest

    def cancel(self, cfg, job):
        self.finished[job["id"]] = "cancelled"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    fakes = {name: FakeBackend() for name in BACKENDS}
    for name, fake in fakes.items():
        monkeypatch.setitem(BACKENDS, name, fake)
    cfg = load_config(tmp_path / "none.toml")
    conn = ledger.connect(tmp_path / "ledger.db")
    return cfg, conn, fakes, tmp_path


def queue(conn, script="a.py", priority=0, **spec):
    job_id = ledger.new_job_id()
    full = {"script": script, "hours": 1.0, "vram": 8, "exclude": []} | spec
    ledger.enqueue(conn, job_id, full, priority)
    return job_id


def test_failed_submit_moves_to_next_backend(env):
    cfg, conn, fakes, _ = env
    fakes["spark"].fail_submit = True
    job_id = queue(conn)
    scheduler.tick(cfg, conn)                      # spark refuses
    assert ledger.get_job(conn, job_id)["status"] == "queued"
    scheduler.tick(cfg, conn)                      # kaggle takes it
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "running" and job["backend"] == "kaggle"


def test_every_backend_failing_fails_the_job(env):
    cfg, conn, fakes, _ = env
    for fake in fakes.values():
        fake.fail_submit = True
    job_id = queue(conn)
    for _ in range(5):
        scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "failed"
    assert "every backend failed" in job["error"]


def test_priority_then_age(env):
    cfg, conn, fakes, _ = env
    low = queue(conn, backend="spark")
    high = queue(conn, backend="spark", priority=3)
    scheduler.tick(cfg, conn)
    assert fakes["spark"].submitted == [high]      # spark takes one job at a time
    fakes["spark"].finished[high] = "done"
    scheduler.tick(cfg, conn)
    assert fakes["spark"].submitted == [high, low]


def test_finished_job_is_charged_and_outputs_collected(env):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="colab")
    scheduler.tick(cfg, conn)
    fakes["colab"].finished[job_id] = "done"
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "done"
    assert (common.DATA_DIR / "jobs" / job_id / "outputs" / "result.txt").exists()


def bundle_of(files):
    import io
    import tarfile
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buffer.getvalue()).decode()


def test_api_submit_status_cancel(env):
    from gpupool.server import create_app
    cfg, _conn, fakes, tmp_path = env
    cfg["server"]["token"] = "t"
    app = create_app(cfg, db_path=tmp_path / "ledger.db", run_scheduler=False)
    http = TestClient(app)
    auth = {"Authorization": "Bearer t"}

    assert http.get("/api/budget").status_code == 401
    body = {"script": "train.py", "hours": 0.5, "bundle_b64": bundle_of({"train.py": "print(1)"})}
    job = http.post("/api/jobs", json=body, headers=auth).json()
    assert job["status"] == "running" and job["backend"] == "spark"

    missing = dict(body, script="nope.py")
    assert http.post("/api/jobs", json=missing, headers=auth).status_code == 400

    cancelled = http.post(f"/api/jobs/{job['id']}/cancel", headers=auth).json()
    assert cancelled["status"] == "cancelled"
    assert http.get("/").status_code == 200
