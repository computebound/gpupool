"""Pick a backend and GPU for a job.

A job asks for: minimum GPU memory, estimated hours, and optionally a
specific GPU or backend. The router walks backends in the configured
order and returns the first that fits, plus the reasons it skipped the
others. Agents should read those reasons; they explain the choice.
"""

from dataclasses import dataclass, field

from . import ledger
from .config import budget_of


@dataclass
class Request:
    vram_gb: float = 0
    hours: float = 1.0
    gpu: str = ""          # e.g. "a100"; empty = any GPU with enough memory
    backend: str = ""      # force one backend
    allow_spend: bool = False
    exclude: list = field(default_factory=list)   # backends already tried and failed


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


def check_backend(conn, cfg, backend, req):
    """Return (Choice, None) if the backend fits, else (None, reason)."""
    section = cfg[backend]
    if not section.get("enabled", True):
        return None, "disabled in config"

    max_hours = section.get("max_session_hours")
    if max_hours and req.hours > max_hours:
        return None, f"job needs {req.hours}h, sessions cap at {max_hours}h"

    gpus = gpu_candidates(section, req)
    if not gpus:
        wanted = req.gpu or f">= {req.vram_gb} GB"
        return None, f"no GPU matching {wanted} (has {', '.join(section['gpus'])})"

    if backend == "spark":
        busy = len(ledger.running_jobs(conn, "spark"))
        if busy >= section["max_concurrent"]:
            return None, f"busy: {busy} job(s) running"
        return Choice("spark", gpus[0], 0.0, "free"), None

    amount, unit, _period = budget_of(cfg, backend)
    left = remaining(conn, cfg, backend)
    gpu = gpus[0]
    cost = req.hours * section["rate"][gpu]

    over_budget = cost > left
    if over_budget and backend == "modal" and (req.allow_spend or section["allow_spend"]):
        return Choice(backend, gpu, cost, unit + " (PAID beyond credit)"), None
    if over_budget:
        return None, f"needs {cost:.1f} {unit}, only {max(left, 0):.1f} of {amount} left"
    return Choice(backend, gpu, cost, unit), None


def plan(conn, cfg, req):
    order = [req.backend] if req.backend else cfg["order"]
    result = Plan(choice=None)
    for backend in order:
        if backend in req.exclude:
            result.skipped.append((backend, "already failed for this job"))
            continue
        choice, reason = check_backend(conn, cfg, backend, req)
        if choice:
            result.choice = choice
            return result
        result.skipped.append((backend, reason))
    return result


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
