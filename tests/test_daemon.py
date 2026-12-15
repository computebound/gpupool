"""Scheduler and HTTP API, with in-memory fake backends (no CLIs needed)."""

import base64
import threading
import time

import pytest
from fastapi.testclient import TestClient

from gpupool import ledger, router, scheduler
from gpupool.backends import BACKENDS, BackendError, common
from gpupool.config import load_config


class FakeBackend:
    """Records submits; jobs finish when the test says so."""

    def __init__(self, fail_submit=False):
        self.fail_submit = fail_submit      # True, or an exception to raise
        self.timeout_after_accept = False   # take the job, then time out
        self.status_error = None            # set to make status checks fail
        self.submitted = []
        self.finished = {}

    def remote_ref(self, cfg, job_id):
        return f"ref-{job_id}"

    def submit(self, cfg, job_id, gpu, workdir, script, args, pip, hours):
        if isinstance(self.fail_submit, Exception):
            raise self.fail_submit
        if self.fail_submit:
            raise BackendError("quota exceeded")
        self.submitted.append(job_id)
        if self.timeout_after_accept:
            raise BackendError("timed out after 300s: kaggle kernels push")
        return f"ref-{job_id}"

    def status(self, cfg, job):
        if isinstance(self.status_error, Exception):
            raise self.status_error
        if self.status_error:
            raise BackendError(self.status_error)
        if job["id"] in self.finished:
            return self.finished[job["id"]]
        return "running" if job["id"] in self.submitted else "missing"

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


@pytest.fixture
def clock(monkeypatch):
    """Control time.time() in the scheduler, router and ledger."""
    now = {"t": time.time()}
    fake = type("FakeTime", (), {"time": staticmethod(lambda: now["t"]),
                                 "sleep": staticmethod(time.sleep)})
    for module in (scheduler, router, ledger):
        monkeypatch.setattr(module, "time", fake)
    return now


def test_failed_submit_moves_to_next_backend(env):
    cfg, conn, fakes, _ = env
    fakes["spark"].fail_submit = True
    job_id = queue(conn)
    scheduler.tick(cfg, conn)                      # spark refuses
    assert ledger.get_job(conn, job_id)["status"] == "queued"
    scheduler.tick(cfg, conn)                      # kaggle takes it
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "running" and job["backend"] == "kaggle"


def test_refusing_backend_is_retried_after_a_pause(env, clock):
    cfg, conn, fakes, _ = env
    fakes["spark"].fail_submit = True
    job_id = queue(conn, backend="spark")
    scheduler.tick(cfg, conn)
    assert "retry in 2 min" in ledger.get_job(conn, job_id)["error"]
    scheduler.tick(cfg, conn)                      # still cooling: not tried again
    assert ledger.get_job(conn, job_id)["status"] == "queued"
    fakes["spark"].fail_submit = False             # the blip is over
    clock["t"] += 121
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "running"


def test_every_backend_failing_fails_the_job(env, clock):
    cfg, conn, fakes, _ = env
    for fake in fakes.values():
        fake.fail_submit = True
    job_id = queue(conn)
    for _ in range(20):
        scheduler.tick(cfg, conn)
        clock["t"] += 600                          # past every pause
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "failed"
    assert "no backend can run this job" in job["error"]
    assert sum(len(f.submitted) for f in fakes.values()) == 0


def test_unexpected_submit_error_requeues_instead_of_sticking(env):
    cfg, conn, fakes, _ = env
    fakes["spark"].fail_submit = KeyError("bug in a backend")
    job_id = queue(conn)
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "queued"
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["backend"] == "kaggle"


def test_impossible_job_fails_at_once(env):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, vram=500)
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "failed" and "no backend can run this job" in job["error"]


def test_job_waits_while_spark_memory_is_used(env, spark_memory):
    cfg, conn, fakes, _ = env
    spark_memory["gb"] = 20                        # vLLM is using the rest
    job_id = queue(conn, vram=60, backend="spark")
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "queued" and "GB free" in job["error"]
    spark_memory["gb"] = 100
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "running"


def test_unreachable_spark_sends_job_elsewhere(env, spark_memory):
    cfg, conn, fakes, _ = env
    spark_memory["error"] = "unreachable: ssh timed out"
    job_id = queue(conn)
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["backend"] == "kaggle"


def test_crash_after_backend_got_the_job(env):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="spark")
    # the daemon died after the backend took the job, before it was marked running
    ledger.mark_dispatching(conn, job_id, "spark", "gb10", f"ref-{job_id}")
    fakes["spark"].submitted.append(job_id)
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "running" and job["remote_ref"] == f"ref-{job_id}"
    assert fakes["spark"].submitted == [job_id]    # not sent a second time


def test_crash_before_backend_got_the_job(env, clock):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="spark")
    ledger.mark_dispatching(conn, job_id, "spark", "gb10", f"ref-{job_id}")
    scheduler.tick(cfg, conn)                      # spark: "missing" -> back in the queue
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "queued"
    assert "requeued" in [e["kind"] for e in ledger.events(conn, job_id)]
    clock["t"] += 121
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "running"
    assert fakes["spark"].submitted == [job_id]


def test_submit_timeout_after_accept_is_not_sent_twice(env):
    cfg, conn, fakes, _ = env
    fakes["kaggle"].timeout_after_accept = True
    job_id = queue(conn, backend="kaggle")
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "dispatching"
    scheduler.tick(cfg, conn)                      # kaggle says it has it
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "running" and job["backend"] == "kaggle"
    assert fakes["kaggle"].submitted == [job_id]
    assert all(not f.submitted for name, f in fakes.items() if name != "kaggle")


def test_no_capacity_requeues_without_charge(env):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="", vram=30)          # too big for kaggle: colab first
    cfg["spark"]["enabled"] = False
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["backend"] == "colab"
    fakes["colab"].finished[job_id] = "refused"        # Colab had no GPU free
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "running" and job["backend"] == "modal"
    assert job["cost"] == 0
    assert ledger.spent(conn, "colab", "month") == 0


def test_claim_fails_if_job_was_taken(env):
    _cfg, conn, _fakes, _ = env
    job_id = queue(conn)
    assert ledger.mark_dispatching(conn, job_id, "spark", "gb10", "r") is True
    assert ledger.mark_dispatching(conn, job_id, "kaggle", "t4", "r") is False


def test_short_outage_keeps_job_running(env, clock):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="spark")
    scheduler.tick(cfg, conn)
    fakes["spark"].status_error = "ssh: connect timed out"
    clock["t"] += 600
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "running" and job["status_failures"] == 1
    fakes["spark"].status_error = None
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status_failures"] == 0


def test_daemon_downtime_does_not_count_as_silence(env, clock):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="spark")
    scheduler.tick(cfg, conn)
    clock["t"] += 10 * 3600                        # the daemon was off for 10 h
    ledger.touch_active(conn)                      # what a daemon start does
    fakes["spark"].status_error = "network not up yet"
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "running"


def test_crashing_status_check_still_ends_as_lost(env, clock):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="colab")
    scheduler.tick(cfg, conn)
    fakes["colab"].status_error = ValueError("invalid literal for int(): ''")
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "running"
    clock["t"] += 4 * 3600
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, job_id)["status"] == "failed"


def test_charge_uses_the_backends_end_time(env, clock):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="colab")
    scheduler.tick(cfg, conn)
    started = ledger.get_job(conn, job_id)["started_at"]
    fakes["colab"].ended_at = lambda cfg, job: started + 3600     # ran 1 h
    fakes["colab"].finished[job_id] = "done"
    clock["t"] += 12 * 3600                        # noticed 12 h later
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["cost"] == pytest.approx(cfg["colab"]["rate"]["t4"], rel=0.01)


def test_long_outage_marks_job_lost(env, clock):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="spark")
    scheduler.tick(cfg, conn)
    fakes["spark"].status_error = "ssh: connect timed out"
    clock["t"] += 4 * 3600
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "failed" and job["error"].startswith("lost:")
    # the Spark slot is free again
    assert ledger.running_jobs(conn, "spark") == []


def test_concurrent_dispatch_submits_once(env):
    cfg, conn, fakes, tmp_path = env
    job_id = queue(conn, backend="colab")
    conns = [ledger.connect(tmp_path / "ledger.db") for _ in range(8)]
    threads = [threading.Thread(target=scheduler.dispatch_one,
                                args=(cfg, c, ledger.get_job(c, job_id))) for c in conns]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fakes["colab"].submitted == [job_id]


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
    job = http.post("/api/jobs", json=body, headers={**auth, "X-Gpupool-Client": "kedar@mini zsh"}).json()
    assert job["status"] == "queued"               # the scheduler places it
    scheduler.tick(cfg, _conn)
    assert http.get(f"/api/jobs/{job['id']}", headers=auth).json()["backend"] == "spark"

    missing = dict(body, script="nope.py")
    assert http.post("/api/jobs", json=missing, headers=auth).status_code == 400
    garbage = dict(body, bundle_b64="not base64 at all!")
    assert http.post("/api/jobs", json=garbage, headers=auth).status_code == 400

    cancelled = http.post(f"/api/jobs/{job['id']}/cancel", headers=auth).json()
    assert cancelled["status"] == "cancelled"

    events = http.get(f"/api/events?job={job['id']}", headers=auth).json()
    assert [e["kind"] for e in events][:1] == ["submitted"]
    assert events[0]["source"] == "kedar@mini zsh"

    retried = http.post(f"/api/jobs/{job['id']}/retry", headers=auth).json()
    assert retried["id"] != job["id"] and retried["status"] == "queued"

    assert http.get("/").status_code == 200
    assert http.get("/healthz").status_code == 200   # no token needed


def test_api_logs_and_outputs_of_jobs_that_never_ran(env):
    from gpupool.server import create_app
    cfg, conn, fakes, tmp_path = env
    http = TestClient(create_app(cfg, db_path=tmp_path / "ledger.db", run_scheduler=False))
    job_id = queue(conn, vram=500)
    scheduler.tick(cfg, conn)                      # fails: nothing has 500 GB
    logs = http.get(f"/api/jobs/{job_id}/logs")
    assert logs.status_code == 200 and "before reaching any backend" in logs.json()["logs"]
    assert http.get(f"/api/jobs/{job_id}/outputs").status_code == 409


def test_watchdog_allows_long_busy_ticks(monkeypatch):
    from gpupool.backends import common as c
    exits = []
    monkeypatch.setattr(scheduler.os, "_exit", lambda code: exits.append(code))
    now = time.time()
    alive = threading.Thread(target=time.sleep, args=(2,))
    alive.start()
    scheduler.STATE.update(thread=alive, tick_started=now - 3 * 3600, tick_finished=now - 4 * 3600)
    monkeypatch.setitem(c.ACTIVITY, "at", now - 60)          # a command started a minute ago
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda t: bool(stop.is_set() or stop.set()))
    scheduler.watchdog(stop)
    assert exits == []
    monkeypatch.setitem(c.ACTIVITY, "at", now - 3 * 3600)    # nothing for 3 h: hung
    stop.clear()
    scheduler.watchdog(stop)
    assert exits == [1]
    alive.join()


def test_health_reports_a_dead_scheduler(env):
    cfg, conn, _fakes, _ = env
    scheduler.STATE.update(thread=threading.Thread(target=lambda: None), tick_finished=None,
                           tick_started=None, started_at=time.time())
    assert scheduler.health(conn, 15)["ok"] is False
