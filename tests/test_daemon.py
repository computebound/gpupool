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

    def __init__(self, fail_submit=False, real_module=None):
        self.fail_submit = fail_submit      # True, or an exception to raise
        self.timeout_after_accept = False   # take the job, then time out
        self.status_error = None            # set to make status checks fail
        self.submitted = []
        self.finished = {}
        self._real_module = real_module

    def discover(self, cfg):
        if self._real_module is not None and hasattr(self._real_module, "discover"):
            return self._real_module.discover(cfg)
        return None

    # Forward balance() to the real module if present so tests exercise real budget logic.
    def balance(self, cfg, force=False, now=None):
        if self._real_module is not None and hasattr(self._real_module, "balance"):
            try:
                return self._real_module.balance(cfg, force=force, now=now)
            except TypeError:
                return self._real_module.balance(cfg, force=force)
        return None

    def remote_ref(self, cfg, job_id):
        return f"ref-{job_id}"

    def submit(self, cfg, job_id, gpu, workdir, script, args, pip, hours, **kw):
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
    fakes = {name: FakeBackend(real_module=mod) for name, mod in BACKENDS.items()}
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
    # Exceeds Spark's 120 GB physical memory and unsupported GPU on cloud backends
    job_id = queue(conn, vram=500, backend="spark")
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
    cfg["spark"]["enabled"] = False
    cfg["kaggle"]["enabled"] = False
    job_id = queue(conn, backend="", vram=30)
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
    job = http.post("/api/jobs", json=body, headers={**auth, "X-Gpupool-Client": "user@host zsh"}).json()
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
    assert events[0]["source"] == "user@host zsh"

    retried = http.post(f"/api/jobs/{job['id']}/retry", headers=auth).json()
    assert retried["id"] != job["id"] and retried["status"] == "queued"

    # Dashboard requires auth when token is set (Bearer or Basic)
    assert http.get("/").status_code == 401
    assert http.get("/", headers=auth).status_code == 200
    basic = base64.b64encode(b"gpupool:t").decode()
    assert http.get("/", headers={"Authorization": f"Basic {basic}"}).status_code == 200
    cfg["server"]["dashboard_public"] = True
    assert http.get("/").status_code == 200
    assert http.get("/healthz").status_code == 200   # no token needed


def test_api_logs_and_outputs_of_jobs_that_never_ran(env):
    from gpupool.server import create_app
    cfg, conn, fakes, tmp_path = env
    http = TestClient(create_app(cfg, db_path=tmp_path / "ledger.db", run_scheduler=False))
    job_id = queue(conn, vram=500, backend="spark")
    scheduler.tick(cfg, conn)                      # fails: spark host only has 120 GB total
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


def test_api_bundle_size_cap_and_streaming_outputs(env):
    import io
    import tarfile
    from gpupool.server import create_app
    cfg, conn, fakes, tmp_path = env
    cfg["server"]["max_bundle_mb"] = 0.0001        # ~104 bytes
    http = TestClient(create_app(cfg, db_path=tmp_path / "ledger.db", run_scheduler=False))
    incompressible = "".join(chr(65 + (i * 37) % 26) for i in range(4000))
    big = {"script": "train.py", "hours": 0.5, "bundle_b64": bundle_of({"train.py": incompressible})}
    assert http.post("/api/jobs", json=big).status_code == 413

    cfg["server"]["max_bundle_mb"] = 10
    job_id = queue(conn, backend="colab")
    scheduler.tick(cfg, conn)
    fakes["colab"].finished[job_id] = "done"
    scheduler.tick(cfg, conn)
    resp = http.get(f"/api/jobs/{job_id}/outputs")
    assert resp.status_code == 200
    with tarfile.open(fileobj=io.BytesIO(resp.content)) as tar:
        assert any(m.name.endswith("result.txt") for m in tar.getmembers())


# --- Issue #2: preserve primary failure when output collection fails -------

def test_primary_failure_preserved_when_fetch_also_fails(env):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="colab")
    scheduler.tick(cfg, conn)
    fakes["colab"].outcome_detail = lambda c, j: {
        "kind": "failed", "phase": "exec", "exit_code": 2, "reason": "exec failed (exit 2)"
    }
    fakes["colab"].fetch = lambda c, j, d: (_ for _ in ()).throw(
        BackendError("no outputs yet; the job has not finished or wrote nothing")
    )
    fakes["colab"].finished[job_id] = "failed"
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "failed"
    assert job["error"] == "exec failed (exit 2)"
    kinds = {e["kind"]: e["message"] for e in ledger.events(conn, job_id)}
    assert "outputs_failed" in kinds
    assert "no outputs yet" in kinds["outputs_failed"]


def test_successful_job_with_failed_fetch_surfaces_fetch_error(env):
    cfg, conn, fakes, _ = env
    job_id = queue(conn, backend="colab")
    scheduler.tick(cfg, conn)
    fakes["colab"].fetch = lambda c, j, d: (_ for _ in ()).throw(BackendError("network drop"))
    fakes["colab"].finished[job_id] = "done"
    scheduler.tick(cfg, conn)
    job = ledger.get_job(conn, job_id)
    assert job["status"] == "done"
    assert "fetch failed: network drop" in job["error"]
    assert any(e["kind"] == "outputs_failed" for e in ledger.events(conn, job_id))


# --- Issues #1 & #3: mocked Colab CLI through colab.drive() + scheduler ----

def _wire_real_colab_with_mock_cli(env, monkeypatch, cli_handler):
    """Put the real colab backend in BACKENDS, running colab.drive() synchronously
    against a mocked `colab` CLI (no real Colab calls, no background subprocesses)."""
    from gpupool.backends import colab
    cfg, conn, fakes, tmp_path = env
    cfg["spark"]["enabled"] = False
    cfg["kaggle"]["enabled"] = False
    monkeypatch.setitem(BACKENDS, "colab", colab)
    monkeypatch.setattr(colab, "run", cli_handler)

    def sync_spawn(job_id, argv):
        folder = common.job_dir(job_id)
        (folder / "driver.exit").unlink(missing_ok=True)
        (folder / "driver.outcome").unlink(missing_ok=True)
        rc = colab.drive(job_id)
        (folder / "driver.exit").write_text(f"{rc}\n")
        return 1

    monkeypatch.setattr(colab, "spawn_driver", sync_spawn)
    return cfg, conn, fakes, tmp_path, colab


def _prepare_src(tmp_path, job_id, script="train.py", code="print('ok')\n"):
    src = common.job_dir(job_id) / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / script).write_text(code)


def _write_archive(dest_path, files):
    import io
    import tarfile
    with tarfile.open(dest_path, "w:gz") as tar:
        for name, content in files.items():
            raw = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))


def test_colab_exit_75_after_allocation_runs_once_and_fails(env, clock, monkeypatch):
    """Issue #1: user script exiting 75 must fail (not requeue), keep outputs, and charge."""
    exec_calls = []

    def mock_cli(cmd, **kw):
        sub = cmd[1]
        if sub == "new":
            return "created"
        if sub == "upload":
            return "uploaded"
        if sub == "exec":
            exec_calls.append(cmd)
            return "wrote marker\nGPUPOOL_EXIT=75\n"
        if sub == "download":
            _write_archive(cmd[-1], {"marker.txt": "ran-once"})
            return "downloaded"
        if sub == "stop":
            return "stopped"
        return ""

    cfg, conn, fakes, tmp_path, _colab = _wire_real_colab_with_mock_cli(env, monkeypatch, mock_cli)
    job_id = queue(conn, vram=48, hours=0.5)
    _prepare_src(tmp_path, job_id)
    scheduler.tick(cfg, conn)                      # dispatches to colab (runs drive synchronously)
    clock["t"] += 1800
    scheduler.tick(cfg, conn)                      # refreshes: sees failed with exit 75

    job = ledger.get_job(conn, job_id)
    assert len(exec_calls) == 1
    assert fakes["modal"].submitted == []          # never re-run elsewhere
    assert job["status"] == "failed"
    assert "exec failed (exit 75)" in job["error"]
    assert (common.job_dir(job_id) / "outputs" / "marker.txt").read_text() == "ran-once"
    assert job["cost"] > 0                         # normal usage accounting


def test_colab_capacity_refusal_falls_back_uncharged_and_respects_pin_and_cap(env, clock, monkeypatch, offline_discovery):
    """Issue #3: confirmed 503 capacity refusal requeues uncharged with diagnostics,
    falls back to Modal, and respects backend pins, budget limits, and retry cap."""
    def mock_cli_503(cmd, **kw):
        if cmd[1] == "new":
            raise BackendError("command failed (1): colab new\nHTTP 503 Service Unavailable: no H100 GPU available")
        return ""

    cfg, conn, fakes, tmp_path, _colab = _wire_real_colab_with_mock_cli(env, monkeypatch, mock_cli_503)

    # 1. Unpinned job falls back to Modal with zero Colab charge and visible event reason
    j1 = queue(conn, vram=48, hours=0.2, gpu="h100")
    _prepare_src(tmp_path, j1)
    scheduler.tick(cfg, conn)                      # dispatches to colab/h100
    scheduler.tick(cfg, conn)                      # sees refused -> requeues -> dispatches to modal
    row = ledger.get_job(conn, j1)
    assert row["status"] == "running" and row["backend"] == "modal"
    assert ledger.spent(conn, "colab", "month") == 0
    requeued = [e for e in ledger.events(conn, j1) if e["kind"] == "requeued"]
    assert len(requeued) == 1
    assert "colab/h100" in requeued[0]["message"]
    assert "503" in requeued[0]["message"]
    assert "retry colab in 2 min" in requeued[0]["message"]

    # 2. Pinned to colab: never falls back to modal, stops after 3 refusals (retry cap)
    j2 = queue(conn, vram=48, hours=0.2, gpu="h100", backend="colab")
    _prepare_src(tmp_path, j2)
    for _ in range(10):
        scheduler.tick(cfg, conn)
        clock["t"] += 600
    row2 = ledger.get_job(conn, j2)
    assert row2["status"] == "failed"
    assert "no backend can run this job" in row2["error"]
    assert j2 not in fakes["modal"].submitted
    assert row2["attempts"] == router.MAX_SUBMIT_FAILURES
    assert ledger.spent(conn, "colab", "month") == 0

    # 3. Budget-blocked fallback (Modal out of budget): waits instead of bypassing budget
    offline_discovery["modal_remaining"] = 0.0
    j3 = queue(conn, vram=48, hours=0.5, gpu="h100")
    _prepare_src(tmp_path, j3)
    scheduler.tick(cfg, conn)                      # colab tries & refuses
    scheduler.tick(cfg, conn)                      # requeued; modal over budget -> waits
    row3 = ledger.get_job(conn, j3)
    assert row3["status"] == "queued"
    assert j3 not in fakes["modal"].submitted


def test_colab_auth_error_drops_colab_immediately_and_redacts_secrets(env, monkeypatch):
    """Issue #3: auth/setup error drops colab immediately without retrying, surfaces sanitized cause."""
    new_calls = []

    def mock_cli_auth(cmd, **kw):
        if cmd[1] == "new":
            new_calls.append(cmd)
            raise BackendError("command failed (1): colab new\n401 Unauthorized: Bearer secret_tok_123 not logged in")
        return ""

    cfg, conn, fakes, tmp_path, _colab = _wire_real_colab_with_mock_cli(env, monkeypatch, mock_cli_auth)
    j = queue(conn, vram=48, hours=0.2, backend="colab")
    _prepare_src(tmp_path, j)
    scheduler.tick(cfg, conn)                      # tries colab once
    scheduler.tick(cfg, conn)                      # refused (permanent) -> hopeless -> fails at once
    row = ledger.get_job(conn, j)
    assert len(new_calls) == 1                     # did NOT retry 3 times
    assert row["status"] == "failed"
    events = [e["message"] for e in ledger.events(conn, j)]
    joined = "\n".join(events)
    assert "secret_tok_123" not in joined
    assert "<redacted>" in joined
    assert "giving up on colab" in joined


def test_colab_uncertain_allocate_reconciles_before_zero_usage(env, clock, monkeypatch):
    """Issue #3: uncertain allocate failure reconciles named session and records cleanup errors separately."""
    # Case A: session confirmed absent -> uncharged requeue & fallback to modal
    def mock_absent(cmd, **kw):
        if cmd[1] == "new":
            raise BackendError("connection reset by peer")
        if cmd[1] == "sessions":
            return "NAME   GPU\nother  T4\n"
        return ""

    cfg, conn, fakes, tmp_path, _colab = _wire_real_colab_with_mock_cli(env, monkeypatch, mock_absent)
    ja = queue(conn, vram=48, hours=0.2)
    _prepare_src(tmp_path, ja)
    scheduler.tick(cfg, conn)
    scheduler.tick(cfg, conn)
    assert ledger.get_job(conn, ja)["backend"] == "modal"
    assert ledger.spent(conn, "colab", "month") == 0

    # Case B: session exists AND stop fails -> NOT zero-usage requeue; failed + cleanup_failed event
    def mock_unconfirmed_cleanup(cmd, **kw):
        if cmd[1] == "new":
            raise BackendError("connection reset by peer")
        if cmd[1] == "sessions":
            return f"NAME   GPU\ngp-{jb}  H100\n"
        if cmd[1] == "stop":
            raise BackendError("stop timed out")
        return ""

    monkeypatch.setattr(_colab, "run", mock_unconfirmed_cleanup)
    jb = queue(conn, vram=48, hours=0.2, gpu="h100")
    _prepare_src(tmp_path, jb)
    scheduler.tick(cfg, conn)
    clock["t"] += 300
    scheduler.tick(cfg, conn)
    row_b = ledger.get_job(conn, jb)
    assert row_b["status"] == "failed"
    assert jb not in fakes["modal"].submitted
    assert "allocate failed on h100" in row_b["error"]
    cleanup_events = [e for e in ledger.events(conn, jb) if e["kind"] == "cleanup_failed"]
    assert len(cleanup_events) == 1
    assert "stop timed out" in cleanup_events[0]["message"]


def test_colab_insufficient_vram_releases_charges_probe_records_observation_and_falls_back(env, clock, monkeypatch):
    """Issue #4: when Colab allocates an undersized 40 GB A100 for a 41 GB job,
    user code does not start, session is released, probe time is billed,
    scoped observation is saved, and scheduler falls back to Modal."""
    stopped = []

    def mock_cli_40gb(cmd, **kw):
        sub = cmd[1]
        if sub == "new":
            return "created"
        if sub == "upload":
            return "uploaded"
        if sub == "exec":
            return (
                'GPUPOOL_DEVICE={"name": "NVIDIA A100-SXM4-40GB", "total_gb": 40.0, "free_gb": 39.5}\n'
                'GPUPOOL_INSUFFICIENT_VRAM={"name": "NVIDIA A100-SXM4-40GB", "total_gb": 40.0, "free_gb": 39.5, "required_gb": 41.0}\n'
                'GPUPOOL_EXIT=74\n'
            )
        if sub == "stop":
            stopped.append(cmd)
            return "stopped"
        raise AssertionError(f"unexpected colab command after insufficient VRAM: {cmd}")

    cfg, conn, fakes, tmp_path, colab = _wire_real_colab_with_mock_cli(env, monkeypatch, mock_cli_40gb)
    # Keep Modal GPU selection simple for fallback
    job_id = queue(conn, vram=41, hours=0.2, gpu="a100")
    _prepare_src(tmp_path, job_id)
    scheduler.tick(cfg, conn)                      # dispatches to colab/a100 -> driver sees 40 GB < 41 GB
    clock["t"] += 120                              # 2 min billable probe time
    monkeypatch.setattr(colab, "ended_at", lambda c, j: clock["t"])
    scheduler.tick(cfg, conn)                      # charges probe, records observation, falls back to modal

    row = ledger.get_job(conn, job_id)
    assert len(stopped) == 1                       # session released immediately
    assert row["status"] == "running" and row["backend"] == "modal"
    assert ledger.spent(conn, "colab", "month") > 0   # billable probe time accounted for
    events = [e["kind"] for e in ledger.events(conn, job_id)]
    assert "probe_charged" in events and "requeued" in events
    obs = ledger.observations(conn, "colab", colab.account_id(cfg), "a100")
    assert len(obs) == 1 and obs[0]["vram_gb"] == 40.0


def test_stale_balance_and_quota_reset_refresh_before_dispatch(env, clock, monkeypatch):
    """Issue #5: stale balances and past reset timestamps refresh before dispatch."""
    cfg, conn, fakes, _ = env
    cfg["spark"]["enabled"] = False
    calls = {"n": 0}
    t0 = clock["t"]

    def fake_kaggle_bal(c, force=False, now=None):
        calls["n"] += 1
        if not force:
            # Stale reading from before the reset timestamp showing 0.0h remaining
            return {
                "backend": "kaggle", "account": "alice", "source": "kaggle quota",
                "unit": "hours", "status": "zero", "supports": {"balance": True, "reset": True},
                "remaining": 0.0, "used": 30.0, "total": 30.0, "billed_cost": None,
                "resets_at": "2020-01-01T00:00:00+00:00", "expires_at": None,
                "observed_at": t0 - 600, "freshness": "cached", "error": None,
            }
        # Forced refresh sees post-reset 30.0h quota
        return {
            "backend": "kaggle", "account": "alice", "source": "kaggle quota",
            "unit": "hours", "status": "known", "supports": {"balance": True, "reset": True},
            "remaining": 30.0, "used": 0.0, "total": 30.0, "billed_cost": None,
            "resets_at": "2099-01-01T00:00:00+00:00", "expires_at": None,
            "observed_at": now or clock["t"], "freshness": "live", "error": None,
        }

    fakes["kaggle"].balance = fake_kaggle_bal
    job_id = queue(conn, vram=8, hours=1.0, backend="kaggle")
    # Read-only plan without force sees stale/zero reading
    p_stale = router.plan(conn, cfg, router.Request(vram_gb=8, hours=1.0, backend="kaggle"), now=clock["t"])
    assert p_stale.choice is None
    # Dispatch forces refresh when stale/past reset and dispatches cleanly!
    scheduler.tick(cfg, conn)
    row = ledger.get_job(conn, job_id)
    assert row["status"] == "running" and row["backend"] == "kaggle"
    assert calls["n"] >= 2
