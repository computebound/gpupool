"""SQLite ledger of jobs and spend.

Every job gets one row. When a job ends we record how long it ran and
what it cost in the backend's unit (Kaggle hours, Colab units, Modal
dollars). Remaining budget = budget - sum(cost) in the current period.
"""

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
CREATE TABLE IF NOT EXISTS adjustments (
    backend     TEXT NOT NULL,
    at          REAL NOT NULL,
    cost        REAL NOT NULL,      -- positive = used, negative = refund
    note        TEXT
);
"""

FINISHED = ("done", "failed", "cancelled")


def connect(path=None):
    if path is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "ledger.db"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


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


def get_job(conn, job_id):
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def list_jobs(conn, limit=20):
    return conn.execute("SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()


def running_jobs(conn, backend):
    return conn.execute(
        "SELECT * FROM jobs WHERE backend = ? AND status = 'running'", (backend,)
    ).fetchall()


def finish_job(conn, job_id, status, rate):
    """Mark a job finished and charge it: wall-clock hours times rate."""
    job = get_job(conn, job_id)
    if job is None or job["status"] in FINISHED:
        return
    ended = time.time()
    hours = (ended - job["started_at"]) / 3600
    conn.execute(
        "UPDATE jobs SET status = ?, ended_at = ?, cost = ? WHERE id = ?",
        (status, ended, hours * rate, job_id),
    )
    conn.commit()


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
    now = now or datetime.now(timezone.utc)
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
    """Budget held by jobs still running: their estimated hours times rate."""
    total = 0.0
    for job in running_jobs(conn, backend):
        total += (job["est_hours"] or 0) * rates.get(job["gpu"], 0)
    return total
