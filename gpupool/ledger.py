"""SQLite ledger of jobs and spend.

Every job gets one row. When a job ends we record how long it ran and
what it cost in the backend's unit (Kaggle hours, Colab units, Modal
dollars). Remaining budget = budget - sum(cost) in the current period.
"""

import json
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone

from .config import DATA_DIR


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    backend     TEXT NOT NULL,
    gpu         TEXT NOT NULL,
    script      TEXT NOT NULL,
    status      TEXT NOT NULL,      -- queued | running | done | failed | cancelled
    remote_ref  TEXT,               -- kernel slug, session name, app name, pid...
    est_hours   REAL,
    started_at  REAL,
    ended_at    REAL,
    cost        REAL DEFAULT 0,     -- in the backend's budget unit
    note        TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          REAL NOT NULL,
    job_id      TEXT,               -- empty for daemon-wide events
    kind        TEXT NOT NULL,      -- submitted, dispatched, finished, ...
    message     TEXT,
    source      TEXT                -- who caused it: scheduler, or the client that called the API
);
CREATE INDEX IF NOT EXISTS events_job ON events (job_id, id);
CREATE TABLE IF NOT EXISTS adjustments (
    backend     TEXT NOT NULL,
    at          REAL NOT NULL,
    cost        REAL NOT NULL,      -- positive = used, negative = refund
    note        TEXT
);
CREATE TABLE IF NOT EXISTS observations (
    backend      TEXT NOT NULL,
    account      TEXT NOT NULL,
    gpu          TEXT NOT NULL,     -- requested/advertised GPU name
    variant      TEXT NOT NULL,     -- observed device variant key (e.g. device name + size)
    vram_gb      REAL,              -- observed total VRAM per device in GB
    vram_free_gb REAL,              -- observed free VRAM per device in GB
    eligible     TEXT NOT NULL,     -- yes | no | unknown
    reason       TEXT,
    observed_at  REAL NOT NULL,
    PRIMARY KEY (backend, account, gpu, variant)
);
CREATE INDEX IF NOT EXISTS observations_lookup ON observations (backend, account, gpu);
"""

# Columns the daemon's queue needs. Added to older ledgers on connect.
QUEUE_COLUMNS = {
    "priority": "INTEGER DEFAULT 0",
    "spec": "TEXT",            # JSON: script, args, pip, vram, hours, gpu, backend, allow_spend, exclude
    "submitted_at": "REAL",
    "attempts": "INTEGER DEFAULT 0",
    "error": "TEXT",           # last dispatch error, or why a queued job is waiting
    "outputs": "TEXT",         # local folder holding fetched outputs
    "last_seen": "REAL",       # last time a status check reached the backend
    "status_failures": "INTEGER DEFAULT 0",  # status checks failed in a row
    "client": "TEXT DEFAULT ''",             # authenticated client name ("owner" or guest name)
    "external_id": "TEXT DEFAULT ''",        # caller-supplied idempotency key for peer forwarding
}

FINISHED = ("done", "failed", "cancelled")
# A job is "active" from the moment we start handing it to a backend.
# "dispatching" only lasts while a submit call runs; after a crash it tells
# the daemon that the backend may already have the job.
ACTIVE = ("dispatching", "running")


def connect(path=None):
    if path is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "ledger.db"
    # check_same_thread=False: the daemon's scheduler thread and request
    # handlers each open their own connection, but FastAPI may hand a
    # connection between threads within one request.
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    add_missing_columns(conn)
    return conn


def add_missing_columns(conn):
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
    for name, kind in QUEUE_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
    conn.commit()


def new_job_id():
    # time for readability, random suffix so two jobs in one second differ
    return "gp" + datetime.now().strftime("%m%d%H%M%S") + secrets.token_hex(2)


def add_job(conn, job_id, backend, gpu, script, est_hours, remote_ref="", note=""):
    conn.execute(
        "INSERT INTO jobs (id, backend, gpu, script, status, remote_ref, est_hours, started_at, note)"
        " VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?)",
        (job_id, backend, gpu, script, remote_ref, est_hours, time.time(), note),
    )
    conn.commit()


# --- queue (used by the daemon) -------------------------------------------

def enqueue(conn, job_id, spec, priority=0, client="", external_id=""):
    conn.execute(
        "INSERT INTO jobs (id, backend, gpu, script, status, est_hours, priority, spec, submitted_at, client, external_id)"
        " VALUES (?, '', '', ?, 'queued', ?, ?, ?, ?, ?, ?)",
        (job_id, spec["script"], spec["hours"], priority, json.dumps(spec), time.time(),
         client or "", external_id or ""),
    )
    conn.commit()


def get_by_external_id(conn, client_name, external_id):
    if not external_id:
        return None
    return conn.execute(
        "SELECT * FROM jobs WHERE client = ? AND external_id = ? ORDER BY submitted_at DESC LIMIT 1",
        (client_name or "", external_id),
    ).fetchone()


def list_jobs_for_client(conn, client_name, limit=20):
    return conn.execute(
        "SELECT * FROM jobs WHERE client = ? ORDER BY COALESCE(started_at, submitted_at) DESC LIMIT ?",
        (client_name, limit),
    ).fetchall()


def client_hours_used(conn, client_name, period="week", now=None):
    """Rolling GPU-hours used + reserved by a specific client in the period."""
    since = period_start(period, now)
    finished = conn.execute(
        "SELECT COALESCE(SUM(MAX(0, ended_at - started_at) / 3600.0), 0)"
        " FROM jobs WHERE client = ? AND started_at IS NOT NULL AND ended_at >= ?",
        (client_name, since),
    ).fetchone()[0]
    pending = conn.execute(
        "SELECT COALESCE(SUM(est_hours), 0)"
        " FROM jobs WHERE client = ? AND status IN ('queued', 'dispatching', 'running')",
        (client_name,),
    ).fetchone()[0]
    return float(finished) + float(pending)


def queued_jobs(conn):
    """Highest priority first, then oldest first."""
    return conn.execute(
        "SELECT * FROM jobs WHERE status = 'queued' ORDER BY priority DESC, submitted_at ASC"
    ).fetchall()


def job_spec(job):
    return json.loads(job["spec"]) if job["spec"] else {}


def mark_dispatching(conn, job_id, backend, gpu, remote_ref):
    """Record where a job is going before the submit call, so a crash
    mid-submit leaves enough behind to find the job again. Returns False if
    the job was no longer queued (someone else took it): then do not submit."""
    now = time.time()
    cursor = conn.execute(
        "UPDATE jobs SET status = 'dispatching', backend = ?, gpu = ?, remote_ref = ?,"
        " started_at = ?, last_seen = ?, status_failures = 0, attempts = attempts + 1"
        " WHERE id = ? AND status = 'queued'",
        (backend, gpu, remote_ref, now, now, job_id),
    )
    conn.commit()
    return cursor.rowcount == 1


def touch_active(conn):
    """At daemon start: time the daemon was down does not count as the
    backend being silent."""
    conn.execute("UPDATE jobs SET last_seen = ? WHERE status IN ('dispatching', 'running')",
                 (time.time(),))
    conn.commit()


def mark_running(conn, job_id, remote_ref):
    conn.execute(
        "UPDATE jobs SET status = 'running', remote_ref = ?, error = NULL"
        " WHERE id = ? AND status = 'dispatching'",
        (remote_ref, job_id),
    )
    conn.commit()


def requeue(conn, job_id):
    """Put a job that a backend refused back in the queue, uncharged."""
    conn.execute(
        "UPDATE jobs SET status = 'queued', backend = '', gpu = '', remote_ref = NULL,"
        " started_at = NULL WHERE id = ? AND status IN ('dispatching', 'running')",
        (job_id,),
    )
    conn.commit()


def active_jobs(conn):
    return conn.execute("SELECT * FROM jobs WHERE status IN ('dispatching', 'running')").fetchall()


def mark_seen(conn, job_id):
    conn.execute("UPDATE jobs SET last_seen = ?, status_failures = 0 WHERE id = ?",
                 (time.time(), job_id))
    conn.commit()


def mark_status_failure(conn, job_id, message):
    conn.execute("UPDATE jobs SET status_failures = status_failures + 1, error = ? WHERE id = ?",
                 (message, job_id))
    conn.commit()


def set_spec(conn, job_id, spec):
    conn.execute("UPDATE jobs SET spec = ? WHERE id = ?", (json.dumps(spec), job_id))
    conn.commit()


def set_error(conn, job_id, message):
    conn.execute("UPDATE jobs SET error = ? WHERE id = ?", (message, job_id))
    conn.commit()


def set_outputs(conn, job_id, path):
    conn.execute("UPDATE jobs SET outputs = ? WHERE id = ?", (str(path), job_id))
    conn.commit()


def fail_queued(conn, job_id, message):
    conn.execute(
        "UPDATE jobs SET status = 'failed', ended_at = ?, error = ? WHERE id = ?",
        (time.time(), message, job_id),
    )
    conn.commit()


def counts(conn):
    rows = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
    return {row["status"]: row["n"] for row in rows}


def cancel_queued(conn, job_id):
    conn.execute(
        "UPDATE jobs SET status = 'cancelled', ended_at = ? WHERE id = ? AND status = 'queued'",
        (time.time(), job_id),
    )
    conn.commit()


def get_job(conn, job_id):
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def list_jobs(conn, limit=20):
    return conn.execute(
        "SELECT * FROM jobs ORDER BY COALESCE(started_at, submitted_at) DESC LIMIT ?", (limit,)
    ).fetchall()


def running_jobs(conn, backend):
    """Jobs holding a slot on a backend: running, or being handed to it."""
    return conn.execute(
        "SELECT * FROM jobs WHERE backend = ? AND status IN ('dispatching', 'running')", (backend,)
    ).fetchall()


def finish_job(conn, job_id, status, rate, error=None, ended_at=None):
    """Mark a job finished and charge it: wall-clock hours times rate.
    ended_at: when the backend says the job ended (else now), so time the
    daemon was down is not charged. Returns False if it had already finished."""
    job = get_job(conn, job_id)
    if job is None or job["status"] in FINISHED:
        return False
    now = time.time()
    started = job["started_at"] or now
    ended = min(max(ended_at or now, started), now)
    hours = (ended - started) / 3600
    cost = hours * rate if rate is not None else 0.0
    conn.execute(
        "UPDATE jobs SET status = ?, ended_at = ?, cost = ?, error = COALESCE(?, error) WHERE id = ?",
        (status, ended, cost, error, job_id),
    )
    conn.commit()
    return True


# --- events: what happened to each job, and who asked -----------------------

def event(conn, job_id, kind, message="", source="scheduler"):
    conn.execute(
        "INSERT INTO events (at, job_id, kind, message, source) VALUES (?, ?, ?, ?, ?)",
        (time.time(), job_id or "", kind, message, source),
    )
    conn.commit()


def events(conn, job_id=None, limit=100):
    """Newest last."""
    if job_id:
        rows = conn.execute("SELECT * FROM events WHERE job_id = ? ORDER BY id DESC LIMIT ?",
                            (job_id, limit)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return list(reversed(rows))


def events_for_client(conn, client_name, job_id=None, limit=100):
    """Newest last, filtered to jobs owned by `client_name`."""
    if job_id:
        rows = conn.execute(
            "SELECT e.* FROM events e JOIN jobs j ON e.job_id = j.id"
            " WHERE j.client = ? AND e.job_id = ? ORDER BY e.id DESC LIMIT ?",
            (client_name, job_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT e.* FROM events e JOIN jobs j ON e.job_id = j.id"
            " WHERE j.client = ? ORDER BY e.id DESC LIMIT ?",
            (client_name, limit),
        ).fetchall()
    return list(reversed(rows))


def last_event(conn, job_id):
    return conn.execute("SELECT * FROM events WHERE job_id = ? ORDER BY id DESC LIMIT 1",
                        (job_id,)).fetchone()


def backup(conn, folder, keep=14):
    """Copy the ledger to folder/ledger-YYYYMMDD.db once a day; keep the newest `keep`."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"ledger-{datetime.now().strftime('%Y%m%d')}.db"
    if target.exists():
        return None
    copy = sqlite3.connect(target)
    with copy:
        conn.backup(copy)
    copy.close()
    for old in sorted(folder.glob("ledger-*.db"))[:-keep]:
        old.unlink()
    return target


def record_observation(conn, backend, account, gpu, variant, vram_gb=None, vram_free_gb=None,
                       eligible="yes", reason="", observed_at=None):
    """Record a scoped hardware or eligibility observation for (backend, account, gpu, variant)."""
    conn.execute(
        "INSERT INTO observations (backend, account, gpu, variant, vram_gb, vram_free_gb, eligible, reason, observed_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(backend, account, gpu, variant) DO UPDATE SET"
        " vram_gb = excluded.vram_gb, vram_free_gb = excluded.vram_free_gb,"
        " eligible = excluded.eligible, reason = excluded.reason, observed_at = excluded.observed_at",
        (backend, account or "default", gpu.lower(), variant or "default", vram_gb, vram_free_gb,
         eligible, reason, observed_at or time.time()),
    )
    conn.commit()


def observations(conn, backend, account, gpu=None):
    """Return stored observations for (backend, account[, gpu]), newest first."""
    acct = account or "default"
    if gpu:
        return conn.execute(
            "SELECT * FROM observations WHERE backend = ? AND account = ? AND gpu = ?"
            " ORDER BY observed_at DESC",
            (backend, acct, gpu.lower()),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM observations WHERE backend = ? AND account = ? ORDER BY observed_at DESC",
        (backend, acct),
    ).fetchall()


def adjust(conn, backend, cost, note=""):
    """Manual correction, e.g. after checking the real number on the website."""
    conn.execute(
        "INSERT INTO adjustments (backend, at, cost, note) VALUES (?, ?, ?, ?)",
        (backend, time.time(), cost, note),
    )
    conn.commit()


def period_start(period, now=None):
    """Start of the current budget period as a unix time.

    week  = rolling last 7 days (Kaggle's exact reset time is not exposed,
            so rolling is the safe, conservative choice).
    month = first day of the current calendar month, UTC.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif isinstance(now, (int, float)):
        now = datetime.fromtimestamp(now, timezone.utc)
    if period == "week":
        return (now - timedelta(days=7)).timestamp()
    if period == "month":
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
    raise ValueError(f"unknown period: {period}")


def spent(conn, backend, period, now=None):
    """Spend in the current period, including an estimate for running jobs."""
    since = period_start(period, now)
    finished = conn.execute(
        "SELECT COALESCE(SUM(cost), 0) FROM jobs WHERE backend = ? AND ended_at >= ?",
        (backend, since),
    ).fetchone()[0]
    adjusted = conn.execute(
        "SELECT COALESCE(SUM(cost), 0) FROM adjustments WHERE backend = ? AND at >= ?",
        (backend, since),
    ).fetchone()[0]
    return finished + adjusted


def reserved(conn, backend, rates):
    """Total estimated budget held by jobs currently active on `backend`."""
    total = 0.0
    for job in running_jobs(conn, backend):
        rate = rates.get(job["gpu"])
        if rate is not None:
            total += (job["est_hours"] or 0) * rate
    return total


def pending_reserved(conn, backend, rates, now=None, as_of=None):
    """Unbilled remaining reservation for active jobs on `backend`.

    When a provider balance was observed at `as_of`, elapsed runtime up to
    `as_of` is already reflected in that balance; subtracting only the
    remaining estimated duration avoids double-counting active usage.
    """
    ref_time = as_of if as_of is not None else (now or time.time())
    total = 0.0
    for job in running_jobs(conn, backend):
        rate = rates.get(job["gpu"])
        if rate is None:
            continue
        est = job["est_hours"] or 0.0
        if job["status"] == "running" and job["started_at"] and as_of is not None:
            elapsed_h = max(0.0, (ref_time - job["started_at"]) / 3600.0)
            rem_h = max(0.0, est - elapsed_h)
        else:
            rem_h = est
        total += rem_h * rate
    return total
