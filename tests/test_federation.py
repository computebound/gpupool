"""Federated peer pools, multi-token RBAC, hop loop prevention, and Docker sandboxing."""

import base64
import io
import json
import tarfile
import urllib.parse

import pytest
from fastapi.testclient import TestClient

from gpupool import ledger, router, scheduler
from gpupool.backends import BACKENDS, BackendError, common, peer, spark
from gpupool.config import load_config
from gpupool.server import create_app


def _bundle(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            raw = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return base64.b64encode(buf.getvalue()).decode()


class _FakeLocalBackend:
    def __init__(self, real_mod):
        self._real = real_mod
        self.submitted = []
        self.finished = {}

    def discover(self, cfg):
        return self._real.discover(cfg)

    def balance(self, cfg, force=False, now=None):
        return self._real.balance(cfg, force=force)

    def remote_ref(self, cfg, job_id):
        return f"local-{job_id}"

    def submit(self, cfg, job_id, gpu, workdir, script, args, pip, hours, **kw):
        self.submitted.append(job_id)
        return f"local-{job_id}"

    def status(self, cfg, job):
        if job["id"] in self.finished:
            return self.finished[job["id"]]
        return "running" if job["id"] in self.submitted else "missing"

    def logs(self, cfg, job, tail=100):
        return f"peer-log:{job['id']}"

    def fetch(self, cfg, job, dest):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "peer_out.txt").write_text(f"from-peer:{job['id']}")
        return dest

    def cancel(self, cfg, job):
        self.finished[job["id"]] = "cancelled"


def _bridge_peer_http(monkeypatch, routes):
    """Route peer.http_call() URLs directly into in-memory FastAPI TestClients."""
    def fake_http_call(url, method="GET", headers=None, body=None, raw=False, timeout=60):
        parsed = urllib.parse.urlsplit(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        client = routes.get(base)
        if client is None:
            raise BackendError(f"cannot reach peer at {url}: no route")
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        resp = client.request(method, path, headers=headers or {}, json=body)
        if resp.status_code >= 400:
            raise BackendError(f"peer {method} {url} -> HTTP {resp.status_code}: {resp.text}")
        return resp.content if raw else resp.json()

    monkeypatch.setattr(peer, "http_call", fake_http_call)


def test_rbac_client_isolation_priority_clamp_and_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    fake_spark = _FakeLocalBackend(spark)
    monkeypatch.setitem(BACKENDS, "spark", fake_spark)

    cfg = load_config(tmp_path / "none.toml")
    cfg["server"]["token"] = "owner-tok"
    cfg["server"]["clients"] = {
        "alice": {
            "token": "alice-tok",
            "backends": ["spark"],
            "allow_spend": False,
            "max_priority": -1,
            "quota_hours_week": 2.0,
        },
    }
    db_path = tmp_path / "ledger.db"
    http = TestClient(create_app(cfg, db_path=db_path, run_scheduler=False))
    owner_h = {"Authorization": "Bearer owner-tok"}
    alice_h = {"Authorization": "Bearer alice-tok"}

    # Capabilities and budget for guest only show allowed backends + guest quota
    caps = http.get("/api/capabilities", headers=alice_h).json()
    assert caps["backends"] == ["spark"]
    assert caps["quota_hours_week"] == 2.0 and caps["quota_hours_left"] == 2.0
    bud = http.get("/api/budget", headers=alice_h).json()
    assert [r["backend"] for r in bud] == ["spark"]

    # Guest cannot access disallowed backend, allow_spend, adjust, or dashboard
    body = {"script": "run.py", "hours": 1.0, "bundle_b64": _bundle({"run.py": "print(1)"})}
    assert http.post("/api/jobs", json={**body, "backend": "modal"}, headers=alice_h).status_code == 403
    assert http.post("/api/jobs", json={**body, "allow_spend": True}, headers=alice_h).status_code == 403
    assert http.post("/api/adjust", json={"backend": "colab", "amount": 1.0}, headers=alice_h).status_code == 403
    assert http.get("/", headers=alice_h).status_code == 401

    # Owner submits priority 0, guest submits priority 10 (clamped to -1)
    alice_job = http.post("/api/jobs", json={**body, "priority": 10}, headers=alice_h).json()
    owner_job = http.post("/api/jobs", json={**body, "priority": 0}, headers=owner_h).json()
    assert alice_job["priority"] == -1
    assert owner_job["priority"] == 0

    # Guest cannot view, read logs, fetch, or cancel owner's job
    assert http.get(f"/api/jobs/{owner_job['id']}", headers=alice_h).status_code == 403
    assert http.get(f"/api/jobs/{owner_job['id']}/logs", headers=alice_h).status_code == 403
    assert http.post(f"/api/jobs/{owner_job['id']}/cancel", headers=alice_h).status_code == 403
    assert [j["id"] for j in http.get("/api/jobs", headers=alice_h).json()] == [alice_job["id"]]
    assert len(http.get("/api/jobs", headers=owner_h).json()) == 2

    # Owner job runs ahead of guest job due to clamped priority
    conn = ledger.connect(db_path)
    scheduler.tick(cfg, conn)
    assert fake_spark.submitted == [owner_job["id"]]

    # Guest weekly quota (2.0h) blocks a 1.5h job when 1.0h is already queued
    assert http.post("/api/jobs", json={**body, "hours": 1.5}, headers=alice_h).status_code == 429


def test_peer_federation_end_to_end_and_idempotency(tmp_path, monkeypatch):
    peer.clear_cache()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.setattr(common, "DATA_DIR", dir_b)

    fake_spark_b = _FakeLocalBackend(spark)
    monkeypatch.setitem(BACKENDS, "spark", fake_spark_b)

    # Daemon B (friend's pool) shares its spark box with Daemon A
    cfg_b = load_config(tmp_path / "none.toml")
    cfg_b["server"]["token"] = "b-owner"
    cfg_b["server"]["clients"] = {
        "peer-a": {
            "token": "shared-tok",
            "backends": ["spark"],
            "allow_spend": False,
            "max_priority": -1,
            "quota_hours_week": 10.0,
        },
    }
    db_b = dir_b / "ledger.db"
    http_b = TestClient(create_app(cfg_b, db_path=db_b, run_scheduler=False))
    _bridge_peer_http(monkeypatch, {"http://friend.local": http_b})

    # Daemon A configures peer:friend (disabling its own local backends)
    cfg_a = load_config(tmp_path / "none.toml")
    for b in ("spark", "kaggle", "colab", "modal"):
        cfg_a[b]["enabled"] = False
    cfg_a["order"] = ["peer:friend"]
    cfg_a["peers"] = {"friend": {"enabled": True, "url": "http://friend.local", "token": "shared-tok"}}
    conn_a = ledger.connect(dir_a / "ledger.db")

    # 1. Read-only budget & plan discover peer:friend without submitting anything
    brows = router.budget_rows(conn_a, cfg_a)
    assert len(brows) == 1 and brows[0]["backend"] == "peer:friend" and brows[0]["left"] == 10.0
    plan = router.plan(conn_a, cfg_a, router.Request(vram_gb=16, hours=1.0))
    assert plan.choice is not None and plan.choice.backend == "peer:friend" and plan.choice.gpu == "gb10"
    assert fake_spark_b.submitted == []

    # 2. Submit on A -> forwards to B -> runs on B -> logs & outputs flow back to A
    src_a = dir_b / "jobs" / "local_src"
    src_a.mkdir(parents=True, exist_ok=True)
    (src_a / "train.py").write_text("print('hi')\n")

    job_a = ledger.new_job_id()
    a_src = common.job_dir(job_a) / "src"
    a_src.mkdir(parents=True, exist_ok=True)
    (a_src / "train.py").write_text("print('hi')\n")
    ledger.enqueue(conn_a, job_a, {"script": "train.py", "hours": 1.0, "vram": 16, "exclude": []})

    scheduler.tick(cfg_a, conn_a)                  # A dispatches to peer:friend
    row_a = ledger.get_job(conn_a, job_a)
    assert row_a["status"] == "running" and row_a["backend"] == "peer:friend"
    peer_job_id = row_a["remote_ref"]

    # Idempotency check: re-submitting with same external_id returns the exact same job on B
    dup = http_b.post(
        "/api/jobs",
        headers={"Authorization": "Bearer shared-tok", "X-Gpupool-Hops": "1"},
        json={"script": "train.py", "hours": 1.0, "vram": 16,
              "bundle_b64": _bundle({"train.py": "print('hi')\n"}), "external_id": job_a},
    ).json()
    assert dup["id"] == peer_job_id

    # B schedules and finishes the job
    conn_b = ledger.connect(db_b)
    scheduler.tick(cfg_b, conn_b)
    assert fake_spark_b.submitted == [peer_job_id]
    fake_spark_b.finished[peer_job_id] = "done"
    scheduler.tick(cfg_b, conn_b)

    # A sees logs, refreshes status to done, and collects outputs from B
    from gpupool.backends import get_backend
    assert f"peer-log:{peer_job_id}" in get_backend("peer:friend").logs(cfg_a, row_a)
    scheduler.tick(cfg_a, conn_a)
    done_a = ledger.get_job(conn_a, job_a)
    assert done_a["status"] == "done"
    assert (common.job_dir(job_a) / "outputs" / "peer_out.txt").read_text() == f"from-peer:{peer_job_id}"


def test_hop_limit_prevents_peer_forwarding_loops(tmp_path, monkeypatch):
    """A forwarded job (X-Gpupool-Hops: 1) can never re-forward to another peer:* backend."""
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    cfg = load_config(tmp_path / "none.toml")
    for b in ("spark", "kaggle", "colab", "modal"):
        cfg[b]["enabled"] = False
    cfg["order"] = ["peer:other"]
    cfg["peers"] = {"other": {"enabled": True, "url": "http://other.local", "token": "t"}}
    cfg["server"]["token"] = "owner-tok"

    http = TestClient(create_app(cfg, db_path=tmp_path / "ledger.db", run_scheduler=False))
    auth = {"Authorization": "Bearer owner-tok", "X-Gpupool-Hops": "1"}

    # With hops=1, peer:other is stripped from capabilities and submit is rejected (no local backends)
    caps = http.get("/api/capabilities", headers=auth).json()
    assert caps["backends"] == []
    resp = http.post(
        "/api/jobs",
        headers=auth,
        json={"script": "a.py", "hours": 0.5, "bundle_b64": _bundle({"a.py": "print(1)"})},
    )
    assert resp.status_code == 403


def test_spark_docker_sandbox_script_isolates_host():
    script = spark.run_script(
        "python3", "train.py", ["--lr", "1e-4"], ["einops"],
        runner="docker", docker_image="nvcr.io/nvidia/pytorch:24.10-py3", docker_network="none",
    )
    assert "docker run --rm --gpus all --network none" in script
    assert '--cidfile "$PWD/container.cid"' in script
    assert '-v "$PWD:/job" -w /job' in script
    assert "-e HOME=/tmp" in script
    assert "$HOME:" not in script
    assert "einops" in script and "train.py --lr 1e-4" in script
