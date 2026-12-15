"""Pick a backend and GPU for a job.

A job asks for: minimum GPU memory, estimated hours, and optionally a
specific GPU or backend. The router walks backends in the configured
order and returns the first that fits, plus the reasons it skipped the
others. Agents should read those reasons; they explain the choice.
"""

import time
from dataclasses import dataclass, field

from . import ledger
from .backends import BackendError, spark
from .config import budget_of


# A backend that refuses a submit is retried after a pause that doubles each
# time (2, 4 min), and dropped for the job after MAX_SUBMIT_FAILURES refusals.
MAX_SUBMIT_FAILURES = 3
RETRY_BASE_SECONDS = 120


def record_failure(spec, backend, now=None):
    """Note in the job's spec that `backend` refused it."""
    now = now or time.time()
    failures = spec.setdefault("failures", {})
    entry = failures.get(backend, {"count": 0, "until": 0})
    entry["count"] += 1
    entry["until"] = now + RETRY_BASE_SECONDS * 2 ** (entry["count"] - 1)
    failures[backend] = entry
    return entry


def given_up(spec, backend):
    """True if this job will not be tried on `backend` again."""
    if backend in spec.get("exclude", []):         # older specs
        return True
    return spec.get("failures", {}).get(backend, {}).get("count", 0) >= MAX_SUBMIT_FAILURES


def cooling(spec, backend, now=None):
    """Seconds until `backend` may be retried for this job, or 0."""
    until = spec.get("failures", {}).get(backend, {}).get("until", 0)
    return max(0, until - (now or time.time()))


@dataclass
class Request:
    vram_gb: float = 0
    hours: float = 1.0
    gpu: str = ""          # e.g. "a100"; empty = any GPU with enough memory
    backend: str = ""      # force one backend
    allow_spend: bool = False
    exclude: list = field(default_factory=list)   # backends given up on for this job
    wait: dict = field(default_factory=dict)      # backend -> seconds until it may be retried


@dataclass
class Choice:
    backend: str
    gpu: str
    cost: float            # estimated, in the backend's unit
    unit: str


@dataclass
class Plan:
    choice: Choice | None
    skipped: list = field(default_factory=list)   # (backend, reason)
    # backends that can never take this job as asked (too much memory, too
    # long, over the whole budget). If every backend is in here, the job fails
    # at once instead of waiting forever.
    impossible: list = field(default_factory=list)


def remaining(conn, cfg, backend):
    """Budget left this period, after finished jobs and running reservations."""
    budget = budget_of(cfg, backend)
    if budget is None:
        return float("inf")
    amount, _unit, period = budget
    used = ledger.spent(conn, backend, period)
    held = ledger.reserved(conn, backend, cfg[backend].get("rate", {}))
    return amount - used - held


def gpu_candidates(section, req):
    """GPUs on this backend with enough memory, cheapest first."""
    rates = section.get("rate", {})
    names = []
    for name, mem in section["gpus"].items():
        if req.gpu and name != req.gpu:
            continue
        if mem < req.vram_gb:
            continue
        names.append(name)
    names.sort(key=lambda n: rates.get(n, 0))
    return names


PERMANENT = True     # the job as asked can never run here
FOR_NOW = False      # it may fit later (busy, budget used up, host down)


def check_backend(conn, cfg, backend, req):
    """Return (Choice, None, _) if the backend fits, else (None, reason, permanent)."""
    section = cfg[backend]
    if not section.get("enabled", True):
        return None, "disabled in config", PERMANENT

    max_hours = section.get("max_session_hours")
    if max_hours and req.hours > max_hours:
        return None, f"job needs {req.hours}h, sessions cap at {max_hours}h", PERMANENT

    gpus = gpu_candidates(section, req)
    if not gpus:
        wanted = req.gpu or f">= {req.vram_gb} GB"
        return None, f"no GPU matching {wanted} (has {', '.join(section['gpus'])})", PERMANENT

    if backend == "spark":
        busy = len(ledger.running_jobs(conn, "spark"))
        if busy >= section["max_concurrent"]:
            return None, f"busy: {busy} job(s) running", FOR_NOW
        if section.get("check_memory", True):
            try:
                free = spark.available_gb(cfg) - section.get("reserve_gb", 4)
            except BackendError as err:
                return None, str(err), FOR_NOW
            if req.vram_gb > free:
                return None, f"only {max(free, 0):.0f} GB free now (other work on the Spark)", FOR_NOW
        return Choice("spark", gpus[0], 0.0, "free"), None, None

    amount, unit, _period = budget_of(cfg, backend)
    left = remaining(conn, cfg, backend)
    gpu = gpus[0]
    cost = req.hours * section["rate"][gpu]

    may_spend = backend == "modal" and (req.allow_spend or section["allow_spend"])
    if cost > left and may_spend:
        return Choice(backend, gpu, cost, unit + " (PAID beyond credit)"), None, None
    if cost > amount:
        return None, f"needs {cost:.1f} {unit}, more than the whole budget of {amount}", PERMANENT
    if cost > left:
        return None, f"needs {cost:.1f} {unit}, only {max(left, 0):.1f} of {amount} left", FOR_NOW
    return Choice(backend, gpu, cost, unit), None, None


def candidates(cfg, req):
    return [req.backend] if req.backend else list(cfg["order"])


def plan(conn, cfg, req):
    result = Plan(choice=None)
    for backend in candidates(cfg, req):
        if backend in req.exclude:
            result.skipped.append((backend, f"refused this job {MAX_SUBMIT_FAILURES} times"))
            result.impossible.append(backend)
            continue
        if req.wait.get(backend, 0) > 0:
            result.skipped.append((backend, f"refused this job; retry in {req.wait[backend] / 60:.0f} min"))
            continue
        choice, reason, permanent = check_backend(conn, cfg, backend, req)
        if choice:
            result.choice = choice
            return result
        result.skipped.append((backend, reason))
        if permanent:
            result.impossible.append(backend)
    return result


def hopeless(cfg, req, result):
    """True if no backend can ever take this job."""
    return result.choice is None and set(candidates(cfg, req)) <= set(result.impossible)


def budget_rows(conn, cfg):
    """One dict per backend: budget, used, held by running jobs, left."""
    rows = []
    for backend in cfg["order"]:
        budget = budget_of(cfg, backend)
        running = len(ledger.running_jobs(conn, backend))
        if budget is None:
            rows.append({"backend": backend, "budget": "unlimited", "running": running})
            continue
        amount, unit, period = budget
        used = ledger.spent(conn, backend, period)
        held = ledger.reserved(conn, backend, cfg[backend].get("rate", {}))
        rows.append({"backend": backend, "unit": unit, "period": period, "budget": amount,
                     "used": round(used, 2), "held_by_running": round(held, 2),
                     "left": round(amount - used - held, 2), "running": running})
    return rows
