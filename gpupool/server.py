"""gpupoold: the control plane. One process on the Mac mini.

It owns the ledger, a job queue, and the scheduler thread that dispatches
queued jobs and watches running ones. Agents and the CLI talk to it over
HTTP (see client.py); a dashboard is served at /.

    gpupool serve                    # 127.0.0.1:8765
    tailscale serve --bg 8765        # reach it from the tailnet
"""

import base64
import html
import io
import tarfile
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from . import ledger, router, scheduler
from .backends import BACKENDS, BackendError
from .backends.common import job_dir
from .config import load_config


class PlanBody(BaseModel):
    vram: float = 0
    hours: float = 1.0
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


def job_json(job):
    row = dict(job)
    row["spec"] = ledger.job_spec(job)
    for key in ("started_at", "ended_at", "submitted_at"):
        if row.get(key):
            row[key] = datetime.fromtimestamp(row[key]).isoformat(timespec="seconds")
    return row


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

    app = FastAPI(title="gpupoold", lifespan=lifespan)

    def db():
        conn = ledger.connect(db_path)
        try:
            yield conn
        finally:
            conn.close()

    def check_token(authorization: str = Header(default="")):
        token = cfg["server"]["token"]
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "bad or missing token")

    api = [Depends(check_token)]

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
                "skipped": [{"backend": b, "reason": r} for b, r in result.skipped]}

    @app.post("/api/jobs", dependencies=api)
    def submit(body: SubmitBody, conn=Depends(db)):
        if body.backend and body.backend not in BACKENDS:
            raise HTTPException(400, f"unknown backend {body.backend}")
        job_id = ledger.new_job_id()
        src = job_dir(job_id) / "src"
        src.mkdir(parents=True, exist_ok=True)
        data = base64.b64decode(body.bundle_b64)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(src, filter="data")
        if not (src / body.script).exists():
            raise HTTPException(400, f"{body.script} is not in the uploaded work dir")

        spec = body.model_dump(exclude={"bundle_b64", "priority"})
        spec["exclude"] = []
        ledger.enqueue(conn, job_id, spec, body.priority)
        # dispatch now rather than waiting for the next tick
        scheduler.dispatch_one(cfg, conn, ledger.get_job(conn, job_id))
        return job_json(ledger.get_job(conn, job_id))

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
        try:
            return {"logs": BACKENDS[job["backend"]].logs(cfg, job, tail)}
        except BackendError as err:
            raise HTTPException(502, str(err))

    @app.get("/api/jobs/{job_id}/outputs", dependencies=api)
    def outputs(job_id: str, conn=Depends(db)):
        job = find_job(conn, job_id)
        if not job["outputs"]:
            raise HTTPException(409, f"no outputs yet (status {job['status']})")
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            tar.add(job["outputs"], arcname=".")
        return Response(buffer.getvalue(), media_type="application/gzip")

    @app.post("/api/jobs/{job_id}/cancel", dependencies=api)
    def cancel(job_id: str, conn=Depends(db)):
        job = find_job(conn, job_id)
        if job["status"] == "queued":
            ledger.cancel_queued(conn, job_id)
        elif job["status"] == "running":
            try:
                BACKENDS[job["backend"]].cancel(cfg, job)
            except BackendError as err:
                raise HTTPException(502, str(err))
            ledger.finish_job(conn, job_id, "cancelled",
                              scheduler.rate_for(cfg, job["backend"], job["gpu"]))
        return job_json(ledger.get_job(conn, job_id))

    @app.post("/api/adjust", dependencies=api)
    def adjust(body: AdjustBody, conn=Depends(db)):
        ledger.adjust(conn, body.backend, body.amount, body.note)
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def dashboard(conn=Depends(db)):
        # Read-only page. Shows nothing secret, but put it behind Tailscale anyway.
        return render_dashboard(router.budget_rows(conn, cfg),
                                [job_json(j) for j in ledger.list_jobs(conn, 50)])

    return app


def render_dashboard(budgets, jobs):
    def cell(value):
        return f"<td>{html.escape(str(value if value is not None else ''))}</td>"

    budget_rows = ""
    for b in budgets:
        if b["budget"] == "unlimited":
            budget_rows += "<tr>" + cell(b["backend"]) + cell("unlimited") + cell("") + cell("") \
                + cell(b["running"]) + "</tr>"
        else:
            budget_rows += "<tr>" + cell(b["backend"]) + cell(f"{b['left']} {b['unit']}") \
                + cell(f"{b['used']} used, {b['held_by_running']} held") \
                + cell(f"{b['budget']} / {b['period']}") + cell(b["running"]) + "</tr>"

    job_rows = ""
    for j in jobs:
        job_rows += f"<tr class='{html.escape(j['status'])}'>" + cell(j["id"]) + cell(j["status"]) \
            + cell(j["script"]) + cell(f"{j['backend']}/{j['gpu']}" if j["backend"] else "") \
            + cell(j["submitted_at"] or j["started_at"]) + cell(round(j["cost"] or 0, 2)) \
            + cell(j["error"]) + "</tr>"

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
<h2>Budgets</h2>
<table><tr><th>backend</th><th>left</th><th>spend</th><th>budget</th><th>running</th></tr>
{budget_rows}</table>
<h2>Jobs</h2>
<table><tr><th>id</th><th>status</th><th>script</th><th>where</th><th>when</th><th>cost</th><th>note</th></tr>
{job_rows}</table>
<p>Refreshes every 15 s. Budget figures are ledger estimates.</p>
</body></html>"""


def serve(host=None, port=None):
    import uvicorn
    cfg = load_config()
    uvicorn.run(create_app(cfg), host=host or cfg["server"]["host"], port=port or cfg["server"]["port"])
