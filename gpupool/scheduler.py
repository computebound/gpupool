"""The daemon's scheduler: one `tick` every few seconds.

A tick does two things, in order:

1. Refresh active jobs. When one ends, charge it in the ledger, pull its
   outputs into the job folder, and send a notification. A job whose
   backend cannot be reached for `lost_after_minutes` is marked failed.
2. Dispatch queued jobs, highest priority first. A job waits in the queue
   while nothing fits now (Spark busy, budgets low). A job that can never
   fit (too much memory, longer than every session cap) fails at once.
   If a backend refuses a submit, the job goes back in the queue and that
   backend is retried later, with a growing pause; after three refusals
   it is dropped for the job.

Script failures are not retried: a bug fails the same way everywhere.

Job states: queued -> dispatching -> running -> done | failed | cancelled.
"dispatching" is written before the submit call, together with the name
the job will have on the backend, so a crash in the middle of a submit
leaves enough behind to find the job again on restart.

Everything that changes a job takes LOCK, so the API and the scheduler
never act on the same job at the same time.

A watchdog thread exits the process if a tick hangs or the scheduler
thread dies; launchd (KeepAlive) then starts a fresh daemon.
"""

import logging
import os
import threading
import time
import traceback
import urllib.request

from . import ledger, router
from .backends import BACKENDS, BackendError, get_backend, known_backends, spark
from .backends.common import ACTIVITY, job_dir
from .config import DATA_DIR, backend_section


log = logging.getLogger("gpupoold")

LOCK = threading.RLock()
WAKE = threading.Event()          # set by the API to run a tick now
WATCHDOG_SECONDS = 2400           # longer than any single backend command (max 1800 s)
BACKUP_KEEP = 14

STATE = {
    "started_at": None,
    "tick_started": None,
    "tick_finished": None,
    "last_error": None,
    "thread": None,
}


def rate_for(cfg, backend, gpu):
    configured = backend_section(cfg, backend).get("rate", {}).get(gpu)
    if configured is not None:
        return configured
    discovery = router.discover_backend(cfg, backend)
    for entry in discovery.get("gpus", []):
        if entry["name"].lower() == (gpu or "").lower() and entry.get("rate") is not None:
            return entry["rate"]
    return None


def account_for(cfg, backend):
    mod = get_backend(backend)
    fn = getattr(mod, "account_id", None)
    if fn is not None:
        try:
            return fn(cfg)
        except Exception:
            pass
    return "default"


def record_device_observation(cfg, conn, job, outcome):
    """Persist scoped device/eligibility observations from a driver outcome."""
    if not outcome:
        return
    backend = job["backend"]
    gpu = outcome.get("gpu") or job["gpu"]
    if not backend or not gpu:
        return
    account = account_for(cfg, backend)
    device = outcome.get("device")
    if isinstance(device, dict) and device.get("name"):
        total_gb = device.get("total_gb")
        free_gb = device.get("free_gb")
        size_key = f"{total_gb:.0f}" if total_gb is not None else "unknown"
        variant = f"{device['name']}|{size_key}"
        ledger.record_observation(conn, backend, account, gpu, variant,
                                  vram_gb=total_gb, vram_free_gb=free_gb,
                                  eligible="yes", reason=outcome.get("reason", ""))
    elif outcome.get("category") == "auth" and outcome.get("permanent"):
        ledger.record_observation(conn, backend, account, gpu, "account_restriction",
                                  vram_gb=None, vram_free_gb=None,
                                  eligible="no", reason=outcome.get("reason", "not eligible"))


def charge_probe_time(cfg, conn, job, reason):
    """Account for any billable time spent on a pre-flight device verification probe."""
    rate = rate_for(cfg, job["backend"], job["gpu"])
    if not rate:
        return 0.0
    now = time.time()
    started = job["started_at"] or now
    end_time = backend_end_time(cfg, job) or now
    ended = min(max(end_time, started), now)
    hours = (ended - started) / 3600
    cost = hours * rate
    if cost > 0:
        ledger.adjust(conn, job["backend"], cost, f"probe {job['id']}: {reason}")
    return cost


def request_for(spec, cfg=None):
    now = time.time()
    names = known_backends(cfg) if cfg else list(BACKENDS)
    for b in spec.get("failures", {}):
        if b not in names:
            names.append(b)
    exclude = [b for b in names if router.given_up(spec, b)]
    wait = {b: router.cooling(spec, b, now) for b in names}
    return router.Request(vram_gb=spec.get("vram", 0), hours=spec.get("hours", 1.0),
                          gpu=spec.get("gpu", ""), backend=spec.get("backend", ""),
                          allow_spend=spec.get("allow_spend", False),
                          exclude=exclude, wait=wait,
                          allowed_backends=spec.get("allowed_backends"))


def record(conn, job_id, kind, message="", source="scheduler", level=logging.INFO):
    """Write an event to the ledger and the log file."""
    ledger.event(conn, job_id, kind, message, source)
    log.log(level, "%s %s %s%s", job_id or "-", kind, message, f" [{source}]" if source != "scheduler" else "")


def notify(cfg, title, message):
    """POST to an ntfy topic if one is configured. Never raises."""
    url = cfg.get("server", {}).get("ntfy_url", "")
    if not url:
        return
    request = urllib.request.Request(url, data=message.encode(), headers={"Title": title})
    try:
        urllib.request.urlopen(request, timeout=10)
    except OSError as err:
        log.warning("ntfy failed: %s", err)


# --- finishing jobs --------------------------------------------------------

def backend_outcome(cfg, job):
    """Optional structured outcome from the backend (phase, exit_code, reason, cleanup_error)."""
    fn = getattr(get_backend(job["backend"]), "outcome_detail", None)
    if fn is None:
        return None
    try:
        return fn(cfg, job)
    except Exception:
        return None


def collect_outputs(cfg, conn, job):
    dest = job_dir(job["id"]) / "outputs"
    try:
        get_backend(job["backend"]).fetch(cfg, job, dest)
        ledger.set_outputs(conn, job["id"], dest)
        record(conn, job["id"], "outputs", f"saved to {dest}")
    except BackendError as err:
        msg = str(err).splitlines()[0] if str(err) else type(err).__name__
        if job["status"] == "done" or not job["error"]:
            ledger.set_error(conn, job["id"], f"fetch failed: {msg}")
        record(conn, job["id"], "outputs_failed", msg, level=logging.WARNING)


def backend_end_time(cfg, job):
    """When the backend says the job ended, if it can tell. Charging from this
    keeps time the daemon was down off the bill."""
    ended_at = getattr(get_backend(job["backend"]), "ended_at", None)
    if ended_at is None:
        return None
    try:
        return ended_at(cfg, job)
    except Exception:
        return None


def primary_failure_message(job, outcome):
    if outcome and outcome.get("reason"):
        return outcome["reason"]
    if outcome and outcome.get("exit_code") is not None:
        phase = outcome.get("phase") or "exec"
        return f"{phase} failed (exit {outcome['exit_code']})"
    return f"{job['backend']}/{job['gpu']} failed"


def finish(cfg, conn, job, state, error=None):
    caller_error = error
    outcome = backend_outcome(cfg, job)
    record_device_observation(cfg, conn, job, outcome)
    if state == "failed" and not error:
        error = primary_failure_message(job, outcome)
    rate = rate_for(cfg, job["backend"], job["gpu"])
    end_time = backend_end_time(cfg, job) if state in ("done", "failed") and not caller_error else None
    if not ledger.finish_job(conn, job["id"], state, rate, error, end_time):
        return
    ended = ledger.get_job(conn, job["id"])
    record(conn, job["id"], state, f"on {job['backend']}/{job['gpu']}, cost {ended['cost']:.2f}"
           + (f": {error}" if error else ""))
    if outcome and outcome.get("cleanup_error"):
        record(conn, job["id"], "cleanup_failed",
               f"{job['backend']}/{job['gpu']}: {outcome['cleanup_error']}", level=logging.WARNING)
    if state != "cancelled":
        collect_outputs(cfg, conn, ended)
    notify(cfg, f"gpupool {state}: {job['id']}",
           f"{job['script']} on {job['backend']}/{job['gpu']} ended: {state}")


def lost_after(cfg):
    return cfg["server"].get("lost_after_minutes", 180) * 60


def check_status(cfg, job):
    """Ask the backend about a job. Returns (state, None), or (None, problem)
    if the answer could not be had. Any exception counts as no answer: a
    corrupt pid file or an unknown backend must not leave a job stuck."""
    try:
        mod = get_backend(job["backend"])
        if mod is None:
            return None, f"unknown backend {job['backend']}"
        return mod.status(cfg, job), None
    except Exception as err:
        return None, (str(err).splitlines()[0] if str(err) else type(err).__name__)


def no_answer(cfg, conn, job, problem):
    """The backend did not answer. Keep the job; fail it as lost only after
    lost_after_minutes of silence while the daemon was up."""
    if job["status_failures"] == 0:
        record(conn, job["id"], "unreachable", problem, level=logging.WARNING)
    ledger.mark_status_failure(conn, job["id"], f"status check failed: {problem}")
    silent_for = time.time() - (job["last_seen"] or job["started_at"] or time.time())
    if silent_for > lost_after(cfg):
        finish(cfg, conn, job, "failed",
               f"lost: no answer from {job['backend']} for {silent_for / 3600:.1f} h ({problem})")


def back_to_queue(cfg, conn, job, why, permanent=False, cleanup_error=None):
    """The backend never got a job we tried to send: queue it again."""
    spec = ledger.job_spec(job)
    entry = router.record_failure(spec, job["backend"], permanent=permanent)
    ledger.set_spec(conn, job["id"], spec)
    ledger.requeue(conn, job["id"])
    where = f"{job['backend']}/{job['gpu']}" if job["gpu"] else job["backend"]
    if permanent or entry["count"] >= router.MAX_SUBMIT_FAILURES:
        decision = f"giving up on {job['backend']} for this job"
    else:
        delay = router.RETRY_BASE_SECONDS * 2 ** (entry["count"] - 1) // 60
        decision = f"retry {job['backend']} in {delay} min; trying other eligible backends"
    detail = f"{where}: {why} ({decision})"
    ledger.set_error(conn, job["id"], detail)
    record(conn, job["id"], "requeued", detail, level=logging.WARNING)
    if cleanup_error:
        record(conn, job["id"], "cleanup_failed", f"{where}: {cleanup_error}", level=logging.WARNING)


def refresh_one(cfg, conn, job):
    state, problem = check_status(cfg, job)
    if state == "missing" and job["status"] == "running":
        problem, state = f"{job['backend']} has no record of the job", None
    if problem is not None:
        no_answer(cfg, conn, job, problem)
        return

    if job["status_failures"]:
        record(conn, job["id"], "reachable", f"{job['backend']} answers again")
    ledger.mark_seen(conn, job["id"])

    if state == "refused":
        # the backend would not give it a machine (no capacity / auth): nothing ran
        outcome = backend_outcome(cfg, job) or {}
        record_device_observation(cfg, conn, job, outcome)
        reason = outcome.get("reason") or "no machine available"
        permanent = bool(outcome.get("permanent", False))
        back_to_queue(cfg, conn, job, reason, permanent=permanent,
                      cleanup_error=outcome.get("cleanup_error"))
        WAKE.set()
        return

    if state == "insufficient_vram":
        # Pre-flight verification caught an undersized device before user code ran:
        # record the observation, account for billable probe time, and requeue with bounded fallback.
        outcome = backend_outcome(cfg, job) or {}
        record_device_observation(cfg, conn, job, outcome)
        reason = outcome.get("reason") or "allocated device had insufficient VRAM"
        probe_cost = charge_probe_time(cfg, conn, job, reason)
        if probe_cost > 0:
            record(conn, job["id"], "probe_charged",
                   f"{job['backend']}/{job['gpu']} probe cost {probe_cost:.4f}: {reason}")
        back_to_queue(cfg, conn, job, reason, permanent=False,
                      cleanup_error=outcome.get("cleanup_error"))
        WAKE.set()
        return

    if job["status"] == "dispatching":
        # Left over from a submit that timed out or a crash during a submit.
        if state == "missing":
            back_to_queue(cfg, conn, job, "never got the job (submit was interrupted)")
            return
        ledger.mark_running(conn, job["id"], job["remote_ref"])
        record(conn, job["id"], "running", f"{job['backend']} has it (submit had been interrupted)")

    if state != "running":
        finish(cfg, conn, job, state)


def refresh_running(cfg, conn):
    for job in ledger.active_jobs(conn):
        try:
            refresh_one(cfg, conn, job)
        except Exception:
            # one bad job must not stop the others from being checked
            log.exception("refresh of %s failed", job["id"])
            ledger.set_error(conn, job["id"], f"internal error: {traceback.format_exc().splitlines()[-1]}")


# --- dispatching jobs ------------------------------------------------------

def wait_reason(plan):
    return "waiting: " + "; ".join(f"{b}: {r}" for b, r in plan.skipped)


def keep_waiting(cfg, conn, job, request, plan):
    """Nothing fits now. Fail the job if nothing ever will, else note why it waits."""
    reasons = "; ".join(f"{b}: {r}" for b, r in plan.skipped)
    if router.hopeless(cfg, request, plan):
        ledger.fail_queued(conn, job["id"], f"no backend can run this job: {reasons}")
        record(conn, job["id"], "failed", f"no backend can run this job: {reasons}",
               level=logging.WARNING)
        notify(cfg, f"gpupool failed: {job['id']}", f"{job['script']}: no backend can run it")
        return
    ledger.set_error(conn, job["id"], wait_reason(plan))
    # the reasons hold numbers that change every tick; log them when the
    # job starts waiting and every 10 minutes after
    last = ledger.last_event(conn, job["id"])
    if last is None or last["kind"] != "waiting" or time.time() - last["at"] > 600:
        record(conn, job["id"], "waiting", reasons)


def refused(conn, job_id, spec, backend, failure):
    """A backend clearly refused the job: note it, so it is retried later."""
    entry = router.record_failure(spec, backend)
    ledger.set_spec(conn, job_id, spec)
    first_line = str(failure).splitlines()[0] if str(failure) else type(failure).__name__
    if entry["count"] >= router.MAX_SUBMIT_FAILURES:
        next_try = "giving up on it for this job"
    else:
        next_try = f"retry in {router.RETRY_BASE_SECONDS * 2 ** (entry['count'] - 1) // 60} min"
    ledger.set_error(conn, job_id, f"{backend} refused: {first_line} ({next_try})")
    record(conn, job_id, "submit_failed", f"{backend}: {first_line} ({next_try})",
           level=logging.WARNING)
    WAKE.set()                        # try the next backend right away


def dispatch_one(cfg, conn, job):
    """Try to start one queued job. Returns True if it started."""
    with LOCK:
        job = ledger.get_job(conn, job["id"])
        if job is None or job["status"] != "queued":
            return False
        spec = ledger.job_spec(job)
        request = request_for(spec, cfg)
        plan = router.plan(conn, cfg, request, refresh_balances=True)
        if plan.choice is None:
            keep_waiting(cfg, conn, job, request, plan)
            return False

        choice = plan.choice
        backend = get_backend(choice.backend)
        try:
            ref = backend.remote_ref(cfg, job["id"])
        except Exception as err:
            refused(conn, job["id"], spec, choice.backend, err)
            return False

        # Claim the job. False means another scheduler (a second daemon) took it.
        if not ledger.mark_dispatching(conn, job["id"], choice.backend, choice.gpu, ref):
            return False
        record(conn, job["id"], "dispatching", f"to {choice.backend}/{choice.gpu} as {ref}")
        try:
            try:
                ref = backend.submit(cfg, job["id"], choice.gpu, job_dir(job["id"]) / "src",
                                     spec["script"], spec.get("args", []), spec.get("pip", []),
                                     spec.get("hours", 1.0), vram=spec.get("vram", 0),
                                     provider_id=choice.provider_id) or ref
            except TypeError:
                ref = backend.submit(cfg, job["id"], choice.gpu, job_dir(job["id"]) / "src",
                                     spec["script"], spec.get("args", []), spec.get("pip", []),
                                     spec.get("hours", 1.0)) or ref
        except BackendError as err:
            if str(err).startswith("timed out"):
                # The backend may have the job even though the command did
                # not finish. Leave it "dispatching"; the next tick asks the
                # backend and either marks it running or queues it again.
                ledger.set_error(conn, job["id"], f"{choice.backend}: submit timed out; checking "
                                                  "whether it got the job")
                record(conn, job["id"], "submit_uncertain", str(err).splitlines()[0],
                       level=logging.WARNING)
                return False
            ledger.requeue(conn, job["id"])
            refused(conn, job["id"], spec, choice.backend, err)
            return False
        except Exception as err:          # a bug in a backend: back to the queue, never stuck
            ledger.requeue(conn, job["id"])
            refused(conn, job["id"], spec, choice.backend, err)
            return False

        ledger.mark_running(conn, job["id"], ref)
        if choice.backend == "spark":
            spark.forget_memory()         # the job will use memory: measure again
        est = f"est. {choice.cost:.2f} {choice.unit}" if choice.cost is not None else f"est. unknown ({choice.unit})"
        record(conn, job["id"], "running", f"on {choice.backend}/{choice.gpu} as {ref}, {est}")
        return True


def dispatch_queued(cfg, conn):
    for job in ledger.queued_jobs(conn):
        try:
            dispatch_one(cfg, conn, job)
        except Exception:
            log.exception("dispatch of %s failed", job["id"])


def tick(cfg, conn):
    with LOCK:
        refresh_running(cfg, conn)
        dispatch_queued(cfg, conn)


# --- housekeeping ----------------------------------------------------------

def daily_backup(conn):
    try:
        path = ledger.backup(conn, DATA_DIR / "backups", BACKUP_KEEP)
        if path:
            log.info("ledger backed up to %s", path)
    except Exception:
        log.exception("ledger backup failed")


def health(conn, interval):
    """What /healthz reports. ok = the scheduler thread is alive and ticking."""
    now = time.time()
    thread = STATE["thread"]
    finished = STATE["tick_finished"]
    started = STATE["tick_started"]
    alive = thread is not None and thread.is_alive()
    in_tick = started is not None and (finished is None or started > finished)
    stale = finished is None or now - finished > max(10 * interval, 600)
    ok = alive and not (stale and not in_tick)
    return {
        "ok": ok,
        "scheduler_alive": alive,
        "in_tick_for": round(now - started, 1) if in_tick else 0,
        "last_tick_age": round(now - finished, 1) if finished else None,
        "uptime": round(now - STATE["started_at"], 1) if STATE["started_at"] else None,
        "last_error": STATE["last_error"],
        "jobs": ledger.counts(conn),
    }


# --- threads ---------------------------------------------------------------

def run_forever(cfg, stop_event, interval=15, db_path=None):
    """Scheduler thread body. Keeps going after errors; logs them."""
    conn = ledger.connect(db_path)
    ledger.touch_active(conn)
    record(conn, "", "daemon_started", f"pid {os.getpid()}")
    while not stop_event.is_set():
        STATE["tick_started"] = time.time()
        try:
            tick(cfg, conn)
            STATE["last_error"] = None
        except Exception:
            STATE["last_error"] = traceback.format_exc().splitlines()[-1]
            log.exception("tick failed")
        STATE["tick_finished"] = time.time()
        if db_path is None:
            daily_backup(conn)
        WAKE.wait(interval)
        WAKE.clear()
    record(conn, "", "daemon_stopped", f"pid {os.getpid()}")


def watchdog(stop_event):
    """Exit the process if the scheduler is dead or stuck, so launchd restarts it."""
    while not stop_event.wait(60):
        thread = STATE["thread"]
        started, finished = STATE["tick_started"], STATE["tick_finished"]
        # A tick may run many slow commands in a row; it is stuck only if
        # no command has started for WATCHDOG_SECONDS.
        in_tick = started and (finished is None or started > finished)
        last_progress = max(started or 0, ACTIVITY["at"])
        stuck = in_tick and time.time() - last_progress > WATCHDOG_SECONDS
        if thread is not None and not thread.is_alive():
            log.critical("scheduler thread died; exiting so launchd restarts gpupoold")
            os._exit(1)
        if stuck:
            log.critical("tick stuck for %.0f s; exiting so launchd restarts gpupoold",
                         time.time() - started)
            os._exit(1)


def start(cfg, interval=15, db_path=None, with_watchdog=True):
    stop_event = threading.Event()
    STATE["started_at"] = time.time()
    thread = threading.Thread(target=run_forever, args=(cfg, stop_event, interval, db_path),
                              name="gpupool-scheduler", daemon=True)
    STATE["thread"] = thread
    thread.start()
    if with_watchdog:
        threading.Thread(target=watchdog, args=(stop_event,), name="gpupool-watchdog",
                         daemon=True).start()
    return stop_event
