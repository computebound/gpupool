"""The daemon's scheduler: one `tick` every few seconds.

A tick does two things, in order:

1. Refresh running jobs. When one ends, charge it in the ledger, pull its
   outputs into the job folder, and send a notification.
2. Dispatch queued jobs, highest priority first. A job waits in the queue
   while nothing fits (Spark busy, budgets low). If a backend rejects the
   submit, that backend is excluded for the job and the next tick tries
   the next one. A job fails only when every backend has been excluded.

Script failures are not retried: a bug fails the same way everywhere.
"""

import threading
import traceback
import urllib.request

from . import ledger, router
from .backends import BACKENDS, BackendError
from .backends.common import job_dir


def rate_for(cfg, backend, gpu):
    return cfg[backend].get("rate", {}).get(gpu, 0.0)


def request_for(spec):
    return router.Request(vram_gb=spec.get("vram", 0), hours=spec.get("hours", 1.0),
                          gpu=spec.get("gpu", ""), backend=spec.get("backend", ""),
                          allow_spend=spec.get("allow_spend", False),
                          exclude=spec.get("exclude", []))


def notify(cfg, title, message):
    """POST to an ntfy topic if one is configured. Never raises."""
    url = cfg.get("server", {}).get("ntfy_url", "")
    if not url:
        return
    request = urllib.request.Request(url, data=message.encode(), headers={"Title": title})
    try:
        urllib.request.urlopen(request, timeout=10)
    except OSError as err:
        print(f"[gpupoold] ntfy failed: {err}", flush=True)


def collect_outputs(cfg, conn, job):
    dest = job_dir(job["id"]) / "outputs"
    try:
        BACKENDS[job["backend"]].fetch(cfg, job, dest)
        ledger.set_outputs(conn, job["id"], dest)
    except BackendError as err:
        ledger.set_error(conn, job["id"], f"fetch failed: {err}")


def refresh_running(cfg, conn):
    for job in conn.execute("SELECT * FROM jobs WHERE status = 'running'").fetchall():
        try:
            state = BACKENDS[job["backend"]].status(cfg, job)
        except BackendError as err:
            ledger.set_error(conn, job["id"], f"status check failed: {err}")
            continue
        if state == "running":
            continue
        ledger.finish_job(conn, job["id"], state, rate_for(cfg, job["backend"], job["gpu"]))
        if state != "cancelled":
            collect_outputs(cfg, conn, job)
        notify(cfg, f"gpupool {state}: {job['id']}",
               f"{job['script']} on {job['backend']}/{job['gpu']} ended: {state}")


def dispatch_one(cfg, conn, job):
    """Try to start one queued job. Returns True if it started."""
    spec = ledger.job_spec(job)
    plan = router.plan(conn, cfg, request_for(spec))
    if plan.choice is None:
        reasons = "; ".join(f"{b}: {r}" for b, r in plan.skipped)
        if spec.get("backend"):
            candidates = [spec["backend"]]
        else:
            candidates = cfg["order"]
        untried = [b for b in candidates if b not in spec.get("exclude", [])]
        if not untried:
            ledger.fail_queued(conn, job["id"], f"every backend failed: {reasons}")
            notify(cfg, f"gpupool failed: {job['id']}", f"{job['script']}: every backend failed")
        else:
            ledger.set_error(conn, job["id"], f"waiting: {reasons}")
        return False

    choice = plan.choice
    workdir = job_dir(job["id"]) / "src"
    try:
        ref = BACKENDS[choice.backend].submit(cfg, job["id"], choice.gpu, workdir, spec["script"],
                                              spec.get("args", []), spec.get("pip", []),
                                              spec.get("hours", 1.0))
    except BackendError as err:
        spec["exclude"] = spec.get("exclude", []) + [choice.backend]
        ledger.set_spec(conn, job["id"], spec)
        ledger.set_error(conn, job["id"], f"{choice.backend} submit failed: {err}")
        return False

    ledger.mark_dispatched(conn, job["id"], choice.backend, choice.gpu, ref)
    return True


def dispatch_queued(cfg, conn):
    for job in ledger.queued_jobs(conn):
        dispatch_one(cfg, conn, job)


def tick(cfg, conn):
    refresh_running(cfg, conn)
    dispatch_queued(cfg, conn)


def run_forever(cfg, stop_event, interval=15, db_path=None):
    """Scheduler thread body. Keeps going after errors; logs them."""
    conn = ledger.connect(db_path)
    while not stop_event.is_set():
        try:
            tick(cfg, conn)
        except Exception:
            traceback.print_exc()
        stop_event.wait(interval)


def start(cfg, interval=15, db_path=None):
    stop_event = threading.Event()
    thread = threading.Thread(target=run_forever, args=(cfg, stop_event, interval, db_path),
                              name="gpupool-scheduler", daemon=True)
    thread.start()
    return stop_event
