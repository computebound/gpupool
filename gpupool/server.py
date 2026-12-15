"""gpupoold: the control plane daemon.

It owns the ledger, a job queue, and the scheduler thread that dispatches
queued jobs and watches running ones. Clients and the CLI talk to it over
HTTP (see client.py); a dashboard is served at /.

    gpupool serve                    # host and port from [server] in the config
    tailscale serve --bg <port>      # reach it from your tailnet

GET /healthz needs no token: service checks, monitors and `gpupool doctor`
use it. Everything under /api (and GET / unless server.dashboard_public is
true) requires the configured token.
"""

import base64
import binascii
import hmac
import html
import io
import logging
import logging.handlers
import os
import shutil
import tarfile
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import __version__, ledger, router, scheduler
from .backends import BACKENDS, BackendError
from .backends.common import job_dir
from .config import DATA_DIR, DEFAULT_LOG_FILE, load_config


SUBMIT_WAIT_SECONDS = 10     # how long POST /api/jobs waits to report where the job went


class PlanBody(BaseModel):
    vram: float = Field(0, ge=0)
    hours: float = Field(1.0, gt=0, le=168)    # hours=0 would reserve no budget
    gpu: str = ""
    backend: str = ""
    allow_spend: bool = False


class SubmitBody(PlanBody):
    script: str
    args: list[str] = []
    pip: list[str] = []
    priority: int = 0
    bundle_b64: str                     # tar.gz of the work dir, base64


class AdjustBody(BaseModel):
    backend: str
    amount: float
    note: str = ""


def iso(value):
    return datetime.fromtimestamp(value).isoformat(timespec="seconds") if value else value


def job_json(job):
    row = dict(job)
    row["spec"] = ledger.job_spec(job)
    for key in ("started_at", "ended_at", "submitted_at", "last_seen"):
        row[key] = iso(row.get(key))
    return row


def event_json(event):
    row = dict(event)
    row["at"] = iso(row["at"])
    return row


def caller(request):
    """Who made an API call: the client's own description, else its address."""
    return request.headers.get("x-gpupool-client") or (request.client.host if request.client else "?")


def setup_logging(cfg):
    """Log to a rotating file; uvicorn only reports warnings (no per-request lines)."""
    path = Path(cfg["server"].get("log_file") or DEFAULT_LOG_FILE).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=5_000_000, backupCount=5)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger = logging.getLogger("gpupoold")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    return path


def create_app(cfg=None, db_path=None, run_scheduler=True):
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app):
        stop = None
        if run_scheduler:
            stop = scheduler.start(cfg, cfg["server"]["interval"], db_path)
        yield
        if stop:
            stop.set()
            scheduler.WAKE.set()

    app = FastAPI(title="gpupoold", lifespan=lifespan)

    def db():
        conn = ledger.connect(db_path)
        try:
            yield conn
        finally:
            conn.close()

    def check_token(authorization: str = Header(default="")):
        token = cfg["server"]["token"]
        if token and not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "bad or missing token")

    def check_dashboard_auth(authorization: str = Header(default="")):
        token = cfg["server"]["token"]
        if not token or cfg["server"].get("dashboard_public"):
            return
        if hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            return
        if authorization.startswith("Basic "):
            try:
                decoded = base64.b64decode(authorization[6:].strip()).decode("utf-8")
                _user, _, password = decoded.partition(":")
                if hmac.compare_digest(password.encode(), token.encode()):
                    return
            except (ValueError, binascii.Error):
                pass
        raise HTTPException(401, "authentication required",
                            headers={"WWW-Authenticate": 'Basic realm="gpupoold"'})

    api = [Depends(check_token)]
    dash = [Depends(check_dashboard_auth)]

    def find_job(conn, job_id):
        job = ledger.get_job(conn, job_id)
        if job is None:
            raise HTTPException(404, f"no job {job_id}")
        return job

    @app.get("/api/budget", dependencies=api)
    def budget(conn=Depends(db)):
        return router.budget_rows(conn, cfg)

    @app.post("/api/plan", dependencies=api)
    def plan(body: PlanBody, conn=Depends(db)):
        result = router.plan(conn, cfg, router.Request(body.vram, body.hours, body.gpu,
                                                       body.backend, body.allow_spend))
        choice = result.choice.__dict__ if result.choice else None
        return {"choice": choice,
                "skipped": [{"backend": b, "reason": r} for b, r in result.skipped],
                "details": result.details}

    @app.get("/healthz")
    def healthz(conn=Depends(db)):
        report = scheduler.health(conn, cfg["server"]["interval"]) if run_scheduler else \
            {"ok": True, "scheduler_alive": None}
        report["version"] = __version__
        return JSONResponse(report, status_code=200 if report["ok"] else 503)

    @app.post("/api/jobs", dependencies=api)
    def submit(body: SubmitBody, request: Request, conn=Depends(db)):
        if body.backend and body.backend not in BACKENDS:
            raise HTTPException(400, f"unknown backend {body.backend}")
        max_mb = cfg["server"].get("max_bundle_mb", 100)
        max_bytes = int(max_mb * 1024 * 1024) if max_mb else 0
        if max_bytes and len(body.bundle_b64) > (max_bytes * 4 // 3) + 16:
            raise HTTPException(413, f"work dir bundle exceeds {max_mb} MB limit")
        job_id = ledger.new_job_id()
        src = job_dir(job_id) / "src"
        src.mkdir(parents=True, exist_ok=True)
        try:
            data = base64.b64decode(body.bundle_b64)
            if max_bytes and len(data) > max_bytes:
                shutil.rmtree(job_dir(job_id), ignore_errors=True)
                raise HTTPException(413, f"work dir bundle exceeds {max_mb} MB limit")
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                tar.extractall(src, filter="data")
        except (ValueError, tarfile.TarError) as err:
            shutil.rmtree(job_dir(job_id), ignore_errors=True)
            raise HTTPException(400, f"bad work dir bundle: {err}")
        if not (src / body.script).is_file():
            shutil.rmtree(job_dir(job_id), ignore_errors=True)
            raise HTTPException(400, f"{body.script} is not in the uploaded work dir")

        spec = body.model_dump(exclude={"bundle_b64", "priority"})
        spec["exclude"] = []
        ledger.enqueue(conn, job_id, spec, body.priority)
        scheduler.record(conn, job_id, "submitted",
                         f"{body.script} vram={body.vram} hours={body.hours}"
                         + (f" backend={body.backend}" if body.backend else "")
                         + (f" gpu={body.gpu}" if body.gpu else "")
                         + (f" priority={body.priority}" if body.priority else ""),
                         source=caller(request))
        return job_json(wait_for_dispatch(conn, job_id))

    def wait_for_dispatch(conn, job_id):
        """Wake the scheduler and give it a few seconds to place the job,
        so the reply usually says where it went."""
        if not run_scheduler:
            return ledger.get_job(conn, job_id)
        scheduler.WAKE.set()
        deadline = time.time() + SUBMIT_WAIT_SECONDS
        while time.time() < deadline:
            job = ledger.get_job(conn, job_id)
            if job["status"] != "queued" or job["error"]:
                return job
            time.sleep(0.25)
        return ledger.get_job(conn, job_id)

    @app.post("/api/jobs/{job_id}/retry", dependencies=api)
    def retry(job_id: str, request: Request, conn=Depends(db)):
        """Run a finished job again as a new job, with the same code and settings."""
        old = find_job(conn, job_id)
        if old["status"] not in ledger.FINISHED:
            raise HTTPException(409, f"{job_id} is {old['status']}; retry only finished jobs")
        old_src = job_dir(job_id) / "src"
        if not old_src.is_dir():
            raise HTTPException(410, f"{job_id} has no saved work dir (it was submitted in local mode)")
        spec = ledger.job_spec(old)
        spec["exclude"], spec["failures"] = [], {}
        new_id = ledger.new_job_id()
        shutil.copytree(old_src, job_dir(new_id) / "src")
        ledger.enqueue(conn, new_id, spec, old["priority"] or 0)
        scheduler.record(conn, new_id, "submitted", f"retry of {job_id}", source=caller(request))
        scheduler.record(conn, job_id, "retried", f"as {new_id}", source=caller(request))
        return job_json(wait_for_dispatch(conn, new_id))

    @app.get("/api/events", dependencies=api)
    def events(job: str = "", limit: int = 100, conn=Depends(db)):
        return [event_json(e) for e in ledger.events(conn, job or None, limit)]

    @app.get("/api/jobs", dependencies=api)
    def jobs(limit: int = 50, conn=Depends(db)):
        return [job_json(j) for j in ledger.list_jobs(conn, limit)]

    @app.get("/api/jobs/{job_id}", dependencies=api)
    def job(job_id: str, conn=Depends(db)):
        return job_json(find_job(conn, job_id))

    @app.get("/api/jobs/{job_id}/logs", dependencies=api)
    def logs(job_id: str, tail: int = 100, conn=Depends(db)):
        job = find_job(conn, job_id)
        if job["status"] == "queued":
            return {"logs": f"queued: {job['error'] or 'waiting for a backend'}"}
        if job["backend"] not in BACKENDS:
            # never reached a backend: the events say why
            history = "\n".join(f"{e['at']}  {e['kind']}  {e['message']}"
                                 for e in map(event_json, ledger.events(conn, job_id, tail)))
            return {"logs": f"{job['status']} before reaching any backend: {job['error'] or ''}\n{history}"}
        try:
            return {"logs": BACKENDS[job["backend"]].logs(cfg, job, tail)}
        except BackendError as err:
            raise HTTPException(502, str(err))

    @app.get("/api/jobs/{job_id}/outputs", dependencies=api)
    def outputs(job_id: str, conn=Depends(db)):
        job = find_job(conn, job_id)
        if not job["outputs"] and job["status"] in ("done", "failed") and job["backend"] in BACKENDS:
            # the fetch when the job ended failed or was cut off: try again now
            with scheduler.LOCK:
                scheduler.collect_outputs(cfg, conn, job)
            job = ledger.get_job(conn, job_id)
        if not job["outputs"]:
            raise HTTPException(409, f"no outputs yet (status {job['status']})")
        if not Path(job["outputs"]).is_dir():
            raise HTTPException(410, f"outputs folder {job['outputs']} is gone")
        fd, tmp_path = tempfile.mkstemp(prefix=f"gpupool-{job_id}-", suffix=".tar.gz")
        os.close(fd)
        try:
            with tarfile.open(tmp_path, mode="w:gz") as tar:
                tar.add(job["outputs"], arcname=".")
        except Exception:
            os.unlink(tmp_path)
            raise
        return FileResponse(tmp_path, media_type="application/gzip",
                            filename=f"{job_id}-outputs.tar.gz",
                            background=BackgroundTask(os.unlink, tmp_path))

    @app.post("/api/jobs/{job_id}/cancel", dependencies=api)
    def cancel(job_id: str, request: Request, conn=Depends(db)):
        with scheduler.LOCK:           # never while the scheduler is submitting it
            job = find_job(conn, job_id)
            if job["status"] == "queued":
                ledger.cancel_queued(conn, job_id)
                scheduler.record(conn, job_id, "cancelled", "while queued", source=caller(request))
            elif job["status"] in ledger.ACTIVE:
                try:
                    BACKENDS[job["backend"]].cancel(cfg, job)
                except BackendError as err:
                    raise HTTPException(502, str(err))
                ledger.finish_job(conn, job_id, "cancelled",
                                  scheduler.rate_for(cfg, job["backend"], job["gpu"]))
                scheduler.record(conn, job_id, "cancelled", f"on {job['backend']}", source=caller(request))
            return job_json(ledger.get_job(conn, job_id))

    @app.post("/api/adjust", dependencies=api)
    def adjust(body: AdjustBody, request: Request, conn=Depends(db)):
        ledger.adjust(conn, body.backend, body.amount, body.note)
        scheduler.record(conn, "", "adjust", f"{body.backend} {body.amount:+} {body.note}",
                         source=caller(request))
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse, dependencies=dash)
    def dashboard(conn=Depends(db)):
        report = scheduler.health(conn, cfg["server"]["interval"]) if run_scheduler else {"ok": True}
        return render_dashboard(router.budget_rows(conn, cfg),
                                [job_json(j) for j in ledger.list_jobs(conn, 50)],
                                [event_json(e) for e in ledger.events(conn, None, 30)], report)

    return app


def render_dashboard(budgets, jobs, events=(), report=None):
    def cell(value):
        return f"<td>{html.escape(str(value if value is not None else ''))}</td>"

    budget_rows = ""
    for b in budgets:
        status = b.get("status", "unknown")
        if status == "not_applicable":
            devs = ", ".join(
                f"{d['name']} ({d['free_gb']:.0f} GB free)" if d.get("free_gb") is not None else d["name"]
                for d in (b.get("devices") or [])
            ) or "n/a"
            budget_rows += "<tr>" + cell(b["backend"]) + cell("n/a (self-hosted)") + cell(devs) \
                + cell(f"{b.get('source', '')} ({b.get('freshness', '')})") + cell(b.get("running", 0)) + "</tr>"
        else:
            left_s = f"{b['left']} {b['unit']}" if b.get("left") is not None else status
            detail_parts = []
            if b.get("provider_remaining") is not None:
                detail_parts.append(f"provider {b['provider_remaining']}")
            if b.get("provider_used") is not None:
                detail_parts.append(f"provider used {b['provider_used']}")
            if b.get("billed_cost") is not None:
                detail_parts.append(f"billed {b['billed_cost']}")
            if b.get("local_used"):
                detail_parts.append(f"local {b['local_used']}")
            if b.get("held_by_running"):
                detail_parts.append(f"held {b['held_by_running']}")
            if b.get("user_cap") is not None:
                detail_parts.append(f"cap {b['user_cap']}")
            budget_rows += "<tr>" + cell(b["backend"]) + cell(left_s) + cell(", ".join(detail_parts)) \
                + cell(f"{b.get('source', '')} ({b.get('freshness', '')}; {b.get('limiting_constraint', '')})") \
                + cell(b.get("running", 0)) + "</tr>"

    job_rows = ""
    for j in jobs:
        job_rows += f"<tr class='{html.escape(j['status'])}'>" + cell(j["id"]) + cell(j["status"]) \
            + cell(j["script"]) + cell(f"{j['backend']}/{j['gpu']}" if j["backend"] else "") \
            + cell(j["submitted_at"] or j["started_at"]) + cell(round(j["cost"] or 0, 2)) \
            + cell(j["error"]) + "</tr>"

    event_rows = ""
    for e in reversed(list(events)):
        event_rows += "<tr>" + cell(e["at"]) + cell(e["job_id"]) + cell(e["kind"]) + cell(e["message"]) \
            + cell(e["source"]) + "</tr>"

    report = report or {}
    state = "healthy" if report.get("ok", True) else "UNHEALTHY"
    if report.get("last_error"):
        state += f" (last error: {report['last_error']})"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>gpupool</title>
<style>
 body {{ font: 14px -apple-system, system-ui, sans-serif; margin: 2rem; color: #222; }}
 table {{ border-collapse: collapse; margin-bottom: 2rem; }}
 td, th {{ padding: 4px 12px; border-bottom: 1px solid #ddd; text-align: left; }}
 tr.running td:nth-child(2) {{ color: #0a6; font-weight: 600; }}
 tr.queued td:nth-child(2) {{ color: #a60; }}
 tr.failed td:nth-child(2) {{ color: #c00; }}
 @media (prefers-color-scheme: dark) {{ body {{ background: #111; color: #ddd; }}
   td, th {{ border-color: #333; }} }}
</style></head><body>
<p>Scheduler: <b>{html.escape(state)}</b></p>
<h2>Budgets</h2>
<table><tr><th>backend</th><th>left</th><th>spend</th><th>budget</th><th>running</th></tr>
{budget_rows}</table>
<h2>Jobs</h2>
<table><tr><th>id</th><th>status</th><th>script</th><th>where</th><th>when</th><th>cost</th><th>note</th></tr>
{job_rows}</table>
<h2>Recent events</h2>
<table><tr><th>when</th><th>job</th><th>event</th><th>detail</th><th>by</th></tr>
{event_rows}</table>
<p>Refreshes every 15 s. Budget figures are ledger estimates.</p>
</body></html>"""


def single_instance():
    """Hold an exclusive lock for the life of the process. Two daemons on one
    ledger would each run a scheduler and could both submit the same job.
    Returns the open lock file (keep it), or None if another daemon holds it."""
    import fcntl
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(DATA_DIR / "gpupoold.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def serve(host=None, port=None):
    import sys
    import uvicorn
    cfg = load_config()
    lock = single_instance()
    if lock is None:
        print("gpupoold is already running on this ledger (see `gpupool health`); not starting another",
              file=sys.stderr)
        raise SystemExit(1)
    log_path = setup_logging(cfg)
    host = host or cfg["server"]["host"]
    port = port or cfg["server"]["port"]
    logging.getLogger("gpupoold").info("gpupoold %s listening on %s:%s, log %s",
                                       __version__, host, port, log_path)
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning", access_log=False)
