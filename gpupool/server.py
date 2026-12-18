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
from .backends import BACKENDS, BackendError, get_backend, is_peer, known_backends
from .backends.common import job_dir
from .config import DATA_DIR, DEFAULT_LOG_FILE, backend_section, load_config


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
    external_id: str = ""               # optional idempotency key for peer forwarding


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


def resolve_client(cfg, authorization):
    """Authenticate Bearer token as owner or a scoped guest/peer client.

    Returns a principal dict:
      {name, role ('owner'|'guest'), backends (list|None), allow_spend (bool),
       max_priority (int|None), quota_hours_week (float|None)}
    """
    owner_token = cfg["server"].get("token") or ""
    clients = cfg["server"].get("clients") or {}
    if not owner_token and not clients:
        return {"name": "owner", "role": "owner", "backends": None,
                "allow_spend": True, "max_priority": None, "quota_hours_week": None}
    if owner_token and hmac.compare_digest(authorization.encode(), f"Bearer {owner_token}".encode()):
        return {"name": "owner", "role": "owner", "backends": None,
                "allow_spend": True, "max_priority": None, "quota_hours_week": None}
    for name, entry in clients.items():
        tok = entry.get("token") or ""
        if tok and hmac.compare_digest(authorization.encode(), f"Bearer {tok}".encode()):
            allowed = entry.get("backends")
            quota = entry.get("quota_hours_week")
            return {
                "name": name,
                "role": "guest",
                "backends": list(allowed) if allowed else None,
                "allow_spend": bool(entry.get("allow_spend", False)),
                "max_priority": entry.get("max_priority", -1),
                "quota_hours_week": float(quota) if quota else None,
            }
    raise HTTPException(401, "bad or missing token")


def allowed_backends_for(cfg, principal, hops=0):
    """Compute which backends a caller may view or submit to.

    Forwarded peer calls (hops >= 1) may NEVER re-forward to another peer:*
    backend, guaranteeing a 1-hop maximum and preventing forwarding loops.
    """
    pool = [b for b in cfg["order"] if backend_section(cfg, b).get("enabled", True)]
    if hops >= 1:
        pool = [b for b in pool if not is_peer(b)]
    if principal["backends"] is not None:
        allow = set(principal["backends"])
        pool = [b for b in pool if b in allow]
    return pool


def request_hops(request):
    raw = request.headers.get("x-gpupool-hops", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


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

    def current_client(authorization: str = Header(default="")):
        return resolve_client(cfg, authorization)

    def require_owner(principal=Depends(current_client)):
        if principal["role"] != "owner":
            raise HTTPException(403, "owner access required")
        return principal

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

    dash = [Depends(check_dashboard_auth)]

    def find_job(conn, job_id, principal):
        job = ledger.get_job(conn, job_id)
        if job is None:
            raise HTTPException(404, f"no job {job_id}")
        if principal["role"] != "owner" and (job["client"] or "") != principal["name"]:
            raise HTTPException(403, "cannot access another client's job")
        return job

    @app.get("/api/capabilities")
    def capabilities(request: Request, conn=Depends(db), principal=Depends(current_client)):
        """Read-only summary of local backends & GPUs this caller may use (never forwards to peers)."""
        pool = allowed_backends_for(cfg, principal, hops=max(1, request_hops(request)))
        gpus = []
        unmetered_only = bool(pool)
        for name in pool:
            disc = router.discover_backend(cfg, name)
            bview = router.evaluate_budget(conn, cfg, name, discovery=disc)
            if bview["status"] != "not_applicable":
                unmetered_only = False
            for entry in disc.get("gpus", []):
                gpus.append({
                    "name": entry["name"],
                    "provider_id": entry.get("provider_id", entry["name"]),
                    "source_backend": name,
                    "vram_gb": entry.get("vram_gb"),
                    "vram_free_gb": entry.get("vram_free_gb"),
                    "vram_source": entry.get("vram_source", "unknown"),
                    "rate": entry.get("rate"),
                    "eligible": entry.get("eligible", "unknown"),
                    "freshness": disc.get("freshness", "unknown"),
                    "evidence": f"{name}: {entry.get('evidence', '')}",
                })
        quota_total = principal["quota_hours_week"]
        quota_left = None
        if quota_total is not None:
            used_h = ledger.client_hours_used(conn, principal["name"], period="week")
            quota_left = round(max(quota_total - used_h, 0.0), 4)
        return {
            "client": principal["name"],
            "role": principal["role"],
            "backends": pool,
            "gpus": gpus,
            "unmetered_only": unmetered_only,
            "allow_spend": principal["allow_spend"],
            "max_priority": principal["max_priority"],
            "quota_hours_week": quota_total,
            "quota_hours_left": quota_left,
        }

    @app.get("/api/budget")
    def budget(request: Request, conn=Depends(db), principal=Depends(current_client)):
        pool = allowed_backends_for(cfg, principal, hops=request_hops(request))
        return router.budget_rows(conn, cfg, allowed_backends=pool)

    @app.post("/api/plan")
    def plan(body: PlanBody, request: Request, conn=Depends(db), principal=Depends(current_client)):
        if body.allow_spend and not principal["allow_spend"]:
            raise HTTPException(403, "client is not authorized for allow_spend")
        pool = allowed_backends_for(cfg, principal, hops=request_hops(request))
        if body.backend and body.backend not in pool:
            raise HTTPException(403, f"backend '{body.backend}' is not allowed for this client")
        result = router.plan(conn, cfg, router.Request(body.vram, body.hours, body.gpu,
                                                       body.backend, body.allow_spend,
                                                       allowed_backends=pool))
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

    @app.post("/api/jobs")
    def submit(body: SubmitBody, request: Request, conn=Depends(db), principal=Depends(current_client)):
        hops = request_hops(request)
        if body.allow_spend and not principal["allow_spend"]:
            raise HTTPException(403, "client is not authorized for allow_spend")
        if body.backend and body.backend not in known_backends(cfg):
            raise HTTPException(400, f"unknown backend {body.backend}")
        pool = allowed_backends_for(cfg, principal, hops=hops)
        if body.backend and body.backend not in pool:
            raise HTTPException(403, f"backend '{body.backend}' is not allowed for this client")
        if not pool:
            raise HTTPException(403, "no local backends available for this client")

        # Idempotent peer submission: if external_id was already accepted for this client, return it.
        if body.external_id:
            existing = ledger.get_by_external_id(conn, principal["name"], body.external_id)
            if existing is not None:
                return job_json(existing)

        if principal["quota_hours_week"] is not None:
            used_h = ledger.client_hours_used(conn, principal["name"], period="week")
            if used_h + body.hours > principal["quota_hours_week"]:
                raise HTTPException(
                    429,
                    f"weekly client quota exceeded ({used_h:.2f}h + {body.hours:.2f}h > {principal['quota_hours_week']:.2f}h)",
                )

        priority = body.priority
        if principal["max_priority"] is not None:
            priority = min(priority, principal["max_priority"])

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

        spec = body.model_dump(exclude={"bundle_b64", "priority", "external_id"})
        spec["exclude"] = []
        if principal["role"] != "owner" or hops >= 1:
            spec["allowed_backends"] = pool
        ledger.enqueue(conn, job_id, spec, priority, client=principal["name"],
                       external_id=body.external_id)
        who = caller(request)
        src_label = who if principal["role"] == "owner" else f"{principal['name']} ({who})"
        scheduler.record(conn, job_id, "submitted",
                         f"{body.script} vram={body.vram} hours={body.hours}"
                         + (f" backend={body.backend}" if body.backend else "")
                         + (f" gpu={body.gpu}" if body.gpu else "")
                         + (f" priority={priority}" if priority else ""),
                         source=src_label)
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

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str, request: Request, conn=Depends(db), principal=Depends(current_client)):
        """Run a finished job again as a new job, with the same code and settings."""
        old = find_job(conn, job_id, principal)
        if old["status"] not in ledger.FINISHED:
            raise HTTPException(409, f"{job_id} is {old['status']}; retry only finished jobs")
        old_src = job_dir(job_id) / "src"
        if not old_src.is_dir():
            raise HTTPException(410, f"{job_id} has no saved work dir (it was submitted in local mode)")
        spec = ledger.job_spec(old)
        spec["exclude"], spec["failures"] = [], {}
        priority = old["priority"] or 0
        if principal["max_priority"] is not None:
            priority = min(priority, principal["max_priority"])
        new_id = ledger.new_job_id()
        shutil.copytree(old_src, job_dir(new_id) / "src")
        ledger.enqueue(conn, new_id, spec, priority, client=principal["name"])
        who = caller(request)
        src_label = who if principal["role"] == "owner" else f"{principal['name']} ({who})"
        scheduler.record(conn, new_id, "submitted", f"retry of {job_id}", source=src_label)
        scheduler.record(conn, job_id, "retried", f"as {new_id}", source=src_label)
        return job_json(wait_for_dispatch(conn, new_id))

    @app.get("/api/events")
    def events(job: str = "", limit: int = 100, conn=Depends(db), principal=Depends(current_client)):
        if principal["role"] == "owner":
            rows = ledger.events(conn, job or None, limit)
        else:
            rows = ledger.events_for_client(conn, principal["name"], job or None, limit)
        return [event_json(e) for e in rows]

    @app.get("/api/jobs")
    def jobs(limit: int = 50, conn=Depends(db), principal=Depends(current_client)):
        if principal["role"] == "owner":
            rows = ledger.list_jobs(conn, limit)
        else:
            rows = ledger.list_jobs_for_client(conn, principal["name"], limit)
        return [job_json(j) for j in rows]

    @app.get("/api/jobs/by-external/{external_id}")
    def job_by_external(external_id: str, conn=Depends(db), principal=Depends(current_client)):
        row = ledger.get_by_external_id(conn, principal["name"], external_id)
        if row is None:
            raise HTTPException(404, f"no job for external_id {external_id}")
        return job_json(row)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str, conn=Depends(db), principal=Depends(current_client)):
        return job_json(find_job(conn, job_id, principal))

    @app.get("/api/jobs/{job_id}/logs")
    def logs(job_id: str, tail: int = 100, conn=Depends(db), principal=Depends(current_client)):
        job = find_job(conn, job_id, principal)
        if job["status"] == "queued":
            return {"logs": f"queued: {job['error'] or 'waiting for a backend'}"}
        mod = get_backend(job["backend"])
        if mod is None:
            history = "\n".join(f"{e['at']}  {e['kind']}  {e['message']}"
                                 for e in map(event_json, ledger.events(conn, job_id, tail)))
            return {"logs": f"{job['status']} before reaching any backend: {job['error'] or ''}\n{history}"}
        try:
            return {"logs": mod.logs(cfg, job, tail)}
        except BackendError as err:
            raise HTTPException(502, str(err))

    @app.get("/api/jobs/{job_id}/outputs")
    def outputs(job_id: str, conn=Depends(db), principal=Depends(current_client)):
        job = find_job(conn, job_id, principal)
        if not job["outputs"] and job["status"] in ("done", "failed") and get_backend(job["backend"]) is not None:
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

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str, request: Request, conn=Depends(db), principal=Depends(current_client)):
        with scheduler.LOCK:           # never while the scheduler is submitting it
            job = find_job(conn, job_id, principal)
            who = caller(request)
            src_label = who if principal["role"] == "owner" else f"{principal['name']} ({who})"
            if job["status"] == "queued":
                ledger.cancel_queued(conn, job_id)
                scheduler.record(conn, job_id, "cancelled", "while queued", source=src_label)
            elif job["status"] in ledger.ACTIVE:
                try:
                    get_backend(job["backend"]).cancel(cfg, job)
                except BackendError as err:
                    raise HTTPException(502, str(err))
                ledger.finish_job(conn, job_id, "cancelled",
                                  scheduler.rate_for(cfg, job["backend"], job["gpu"]))
                scheduler.record(conn, job_id, "cancelled", f"on {job['backend']}", source=src_label)
            return job_json(ledger.get_job(conn, job_id))

    @app.post("/api/adjust")
    def adjust(body: AdjustBody, request: Request, conn=Depends(db), _owner=Depends(require_owner)):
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
