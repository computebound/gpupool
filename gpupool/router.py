"""Pick a backend and GPU for a job using provider capability discovery and
scoped runtime observations rather than hardcoded GPU/VRAM ceilings.

A job asks for: minimum GPU memory, estimated hours, and optionally a
specific GPU or backend. Planning is strictly read-only: it never allocates
resources, and it reports evidence, freshness, and uncertainty alongside the
chosen backend or skip reasons.
"""

import time
from dataclasses import dataclass, field

from . import ledger
from .backends import BACKENDS, BackendError
from .config import budget_of


# A backend that refuses a submit is retried after a pause that doubles each
# time (2, 4 min), and dropped for the job after MAX_SUBMIT_FAILURES refusals.
MAX_SUBMIT_FAILURES = 3
RETRY_BASE_SECONDS = 120


def record_failure(spec, backend, now=None, permanent=False):
    """Note in the job's spec that `backend` refused it."""
    now = now or time.time()
    failures = spec.setdefault("failures", {})
    entry = failures.get(backend, {"count": 0, "until": 0})
    if permanent:
        entry["count"] = MAX_SUBMIT_FAILURES
        entry["until"] = 0
    else:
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
    gpu: str = ""          # e.g. "a100"; empty = any eligible GPU
    backend: str = ""      # force one backend
    allow_spend: bool = False
    exclude: list = field(default_factory=list)   # backends given up on for this job
    wait: dict = field(default_factory=dict)      # backend -> seconds until it may be retried


@dataclass
class Choice:
    backend: str
    gpu: str
    cost: float | None     # estimated in backend's unit, or None when pricing is unknown
    unit: str
    provider_id: str = ""
    pricing: str = "estimated"     # free | estimated | unknown
    memory: str = "unknown"        # verified | unknown
    freshness: str = "unknown"     # live | cached | stale | unknown
    evidence: str = ""


@dataclass
class Plan:
    choice: Choice | None
    skipped: list = field(default_factory=list)   # (backend, reason)
    # backends that can never take this job as asked (unsupported hardware,
    # session cap, over whole budget). If every backend is in here, the job
    # fails at once instead of waiting forever.
    impossible: list = field(default_factory=list)
    # Structured per-backend diagnostics: backend, category, reason, permanent, freshness, evidence
    details: list = field(default_factory=list)


def remaining(conn, cfg, backend):
    """Budget left this period, after finished jobs and running reservations."""
    budget = budget_of(cfg, backend)
    if budget is None:
        return float("inf")
    amount, _unit, period = budget
    used = ledger.spent(conn, backend, period)
    held = ledger.reserved(conn, backend, cfg[backend].get("rate", {}))
    return amount - used - held


def observation_ttl(cfg):
    return cfg.get("server", {}).get("observation_ttl_seconds", 86400)


def discover_backend(cfg, backend):
    """Ask a backend for its read-only capability report."""
    mod = BACKENDS.get(backend)
    fn = getattr(mod, "discover", None)
    if fn is not None:
        try:
            return fn(cfg)
        except BackendError as err:
            return {"backend": backend, "account": "default", "source": "discover",
                    "freshness": "unknown", "observed_at": None, "gpus": [],
                    "error": str(err).splitlines()[0], "error_kind": "unreachable"}

    # Fallback for test doubles that do not implement discover().
    section = cfg.get(backend, {})
    rates = section.get("rate", {})
    names = list(section.get("gpus", {}).keys()) or list(rates.keys()) or ["default"]
    gpus = []
    for name in names:
        mem = section.get("gpus", {}).get(name)
        gpus.append({
            "name": name.lower(),
            "provider_id": name,
            "vram_gb": float(mem) if mem is not None else None,
            "vram_free_gb": float(mem) if mem is not None else None,
            "vram_source": "config" if mem is not None else "unknown",
            "rate": rates.get(name),
            "eligible": "unknown",
            "evidence": "test backend fallback",
        })
    return {"backend": backend, "account": "default", "source": "fallback",
            "freshness": "unknown", "observed_at": None, "gpus": gpus,
            "error": None, "error_kind": None}


def summarize_observations(conn, cfg, backend, account, gpu, now):
    """Summarize fresh vs stale observations for (backend, account, gpu)."""
    ttl = observation_ttl(cfg)
    rows = ledger.observations(conn, backend, account, gpu)
    fresh, stale = [], []
    for row in rows:
        if now - row["observed_at"] <= ttl:
            fresh.append(row)
        else:
            stale.append(row)

    fresh_vrams = sorted({round(r["vram_gb"], 1) for r in fresh if r["vram_gb"] is not None})
    stale_vrams = sorted({round(r["vram_gb"], 1) for r in stale if r["vram_gb"] is not None})
    ineligible = next((r["reason"] or "account not eligible" for r in fresh if r["eligible"] == "no"), None)
    freshness = "cached" if fresh else ("stale" if stale else "unknown")
    return {
        "fresh_vrams": fresh_vrams,
        "stale_vrams": stale_vrams,
        "ineligible": ineligible,
        "freshness": freshness,
    }


def _match_gpu(entry, wanted):
    low = wanted.lower()
    return entry["name"].lower() == low or str(entry.get("provider_id", "")).lower() == low


def _evaluate_gpu_candidates(conn, cfg, backend, discovery, req, now):
    """Return (eligible_list, skip_info) where eligible_list holds tuples of
    (tier, gpu_entry, memory_state, freshness, evidence).

    tier 0: live-verified fit or freshly observed >= req.vram_gb
    tier 1: unknown VRAM (unobserved or only stale observations)
    tier 2: only smaller variants freshly observed so far (still eligible because
            larger variants may exist under the same provider GPU name)
    """
    section = cfg[backend]
    rates = section.get("rate", {})
    account = discovery.get("account", "default")
    advertised = list(discovery.get("gpus", []))

    # Also surface GPUs observed for this account that aren't in the static/help list.
    seen_names = {g["name"].lower() for g in advertised}
    for row in ledger.observations(conn, backend, account):
        if now - row["observed_at"] <= observation_ttl(cfg) and row["gpu"] not in seen_names:
            seen_names.add(row["gpu"])
            advertised.append({
                "name": row["gpu"],
                "provider_id": row["gpu"].upper(),
                "vram_gb": None,
                "vram_free_gb": None,
                "vram_source": "unknown",
                "rate": rates.get(row["gpu"]),
                "eligible": row["eligible"],
                "evidence": f"observed on account {account}",
            })

    if req.gpu:
        matched = [g for g in advertised if _match_gpu(g, req.gpu)]
        if not matched:
            if discovery.get("accepts_dynamic_gpu"):
                low = req.gpu.lower()
                matched = [{
                    "name": low,
                    "provider_id": section.get("modal_gpu", {}).get(low) or req.gpu.upper(),
                    "vram_gb": None,
                    "vram_free_gb": None,
                    "vram_source": "unknown",
                    "rate": rates.get(low),
                    "eligible": "unknown",
                    "evidence": f"dynamic {backend} GPU spec {req.gpu}; VRAM verified on start",
                }]
            else:
                names = ", ".join(g["name"] for g in advertised) or "none"
                return [], ("unsupported_hardware",
                            f"GPU '{req.gpu}' not advertised by {backend} (has: {names})",
                            PERMANENT, discovery.get("freshness", "unknown"),
                            discovery.get("source", ""))
    else:
        matched = advertised

    if not matched:
        return [], ("unsupported_hardware", f"no GPUs discovered on {backend}",
                    PERMANENT, discovery.get("freshness", "unknown"), "")

    eligible = []
    skip_reasons = []
    reserve_gb = section.get("reserve_gb", 4) if backend == "spark" else 0

    for entry in matched:
        name = entry["name"].lower()
        obs = summarize_observations(conn, cfg, backend, account, name, now)
        if obs["ineligible"]:
            skip_reasons.append(("account_restriction",
                                 f"{name}: {obs['ineligible']} (account restriction)",
                                 PERMANENT, obs["freshness"], entry.get("evidence", "")))
            continue

        rate = entry.get("rate")
        if rate is None:
            rate = rates.get(name)
        enriched = dict(entry, rate=rate)

        # Live fixed-host memory (SSH host) is authoritative for this machine.
        if entry.get("vram_source") == "live":
            total_gb = entry.get("vram_gb")
            free_gb = entry.get("vram_free_gb")
            if total_gb is not None and req.vram_gb > total_gb:
                skip_reasons.append(("unsupported_hardware",
                                     f"{name}: needs {req.vram_gb} GB, host has {total_gb:.0f} GB total",
                                     PERMANENT, discovery.get("freshness", "live"),
                                     entry.get("evidence", "")))
                continue
            if section.get("check_memory", True) and free_gb is not None:
                usable = free_gb - reserve_gb
                if req.vram_gb > usable:
                    skip_reasons.append(("capacity",
                                         f"only {max(usable, 0):.0f} GB free now (other work on host)",
                                         FOR_NOW, discovery.get("freshness", "live"),
                                         entry.get("evidence", "")))
                    continue
            ev = entry.get("evidence", "")
            if free_gb is not None:
                ev += f"; {free_gb:.0f} GB free ({max(free_gb - reserve_gb, 0):.0f} GB usable)"
            eligible.append((0, enriched, "verified", discovery.get("freshness", "live"), ev))
            continue

        # Cloud / unverified-before-allocation GPU: never enforce a hardcoded ceiling.
        fresh_vrams = obs["fresh_vrams"]
        stale_vrams = obs["stale_vrams"]
        parts = [entry.get("evidence", "")]
        if fresh_vrams:
            vlist = ", ".join(f"{v:.0f} GB" for v in fresh_vrams)
            if req.vram_gb <= 0 or any(v >= req.vram_gb for v in fresh_vrams):
                tier = 0
                parts.append(f"observed {vlist} (fresh); verified on device before user code")
            else:
                tier = 2
                parts.append(f"observed {vlist} (fresh); larger variants possible, will verify on device")
            freshness = "cached"
        elif stale_vrams:
            tier = 1
            vlist = ", ".join(f"{v:.0f} GB" for v in stale_vrams)
            parts.append(f"stale observation {vlist} (expired); memory unknown, will verify on device")
            freshness = "stale"
        else:
            tier = 1
            parts.append("memory unknown; will verify on device before user code")
            freshness = discovery.get("freshness", "unknown")

        eligible.append((tier, enriched, "unknown", freshness, "; ".join(p for p in parts if p)))

    if eligible:
        eligible.sort(key=lambda item: (item[0], item[1]["rate"] is None, item[1]["rate"] or 0.0))
        return eligible, None

    # Prefer temporary capacity skips over permanent mismatches when multiple GPUs failed.
    for info in skip_reasons:
        if not info[2]:
            return [], info
    return [], skip_reasons[0]


PERMANENT = True     # the job as asked can never run here
FOR_NOW = False      # it may fit later (busy, budget used up, host down, unknown pricing)


def check_backend(conn, cfg, backend, req, now=None):
    """Return (Choice, tier, None, detail) if the backend fits,
    else (None, None, reason, detail)."""
    now = now or time.time()
    section = cfg[backend]
    if not section.get("enabled", True):
        return None, None, "disabled in config", {
            "backend": backend, "category": "disabled", "reason": "disabled in config",
            "permanent": PERMANENT, "freshness": "live", "evidence": "enabled = false",
        }

    max_hours = section.get("max_session_hours")
    if max_hours and req.hours > max_hours:
        reason = f"job needs {req.hours}h, sessions cap at {max_hours}h"
        return None, None, reason, {
            "backend": backend, "category": "session_cap", "reason": reason,
            "permanent": PERMANENT, "freshness": "live", "evidence": f"max_session_hours = {max_hours}",
        }

    if backend == "spark":
        busy = len(ledger.running_jobs(conn, "spark"))
        if busy >= section["max_concurrent"]:
            reason = f"busy: {busy} job(s) running"
            return None, None, reason, {
                "backend": backend, "category": "capacity", "reason": reason,
                "permanent": FOR_NOW, "freshness": "live", "evidence": f"max_concurrent = {section['max_concurrent']}",
            }

    discovery = discover_backend(cfg, backend)
    if discovery.get("error") and not discovery.get("gpus") and not discovery.get("accepts_dynamic_gpu"):
        kind = discovery.get("error_kind") or "unreachable"
        perm = PERMANENT if kind in ("unsupported_hardware", "account_restriction") else FOR_NOW
        return None, None, discovery["error"], {
            "backend": backend, "category": kind, "reason": discovery["error"],
            "permanent": perm, "freshness": discovery.get("freshness", "unknown"),
            "evidence": discovery.get("source", ""),
        }

    eligible, skip_info = _evaluate_gpu_candidates(conn, cfg, backend, discovery, req, now)
    if not eligible:
        cat, reason, perm, freshness, ev = skip_info
        return None, None, reason, {
            "backend": backend, "category": cat, "reason": reason,
            "permanent": perm, "freshness": freshness, "evidence": ev,
        }

    budget = budget_of(cfg, backend)
    if budget is None:
        tier, gpu_entry, mem_state, freshness, ev = eligible[0]
        choice = Choice(backend=backend, gpu=gpu_entry["name"], cost=0.0, unit="free",
                        provider_id=gpu_entry.get("provider_id", ""),
                        pricing="free", memory=mem_state, freshness=freshness, evidence=ev)
        return choice, tier, None, {
            "backend": backend, "category": "selected", "reason": "",
            "permanent": False, "freshness": freshness, "evidence": ev,
        }

    amount, unit, _period = budget
    left = remaining(conn, cfg, backend)
    may_spend = backend == "modal" and (req.allow_spend or section.get("allow_spend", False))

    budget_skips = []
    for tier, gpu_entry, mem_state, freshness, ev in eligible:
        gpu = gpu_entry["name"]
        rate = gpu_entry.get("rate")
        if rate is None:
            if backend == "modal" and not may_spend:
                budget_skips.append(("unknown_pricing",
                                     f"unknown pricing for {backend}/{gpu} (set rate in config or pass --allow-spend)",
                                     FOR_NOW, freshness, ev))
                continue
            if left <= 0 and not may_spend:
                budget_skips.append(("budget",
                                     f"no budget left ({max(left, 0):.1f} of {amount} {unit})",
                                     FOR_NOW, freshness, ev))
                continue
            note = f"{ev}; pricing unknown (set {backend}.rate.{gpu} for cost estimates)"
            choice = Choice(backend=backend, gpu=gpu, cost=None,
                            unit=unit + (" (PAID, rate unknown)" if may_spend and left <= 0 else " (rate unknown)"),
                            provider_id=gpu_entry.get("provider_id", ""),
                            pricing="unknown", memory=mem_state, freshness=freshness, evidence=note)
            return choice, tier, None, {
                "backend": backend, "category": "selected", "reason": "",
                "permanent": False, "freshness": freshness, "evidence": note,
            }

        cost = req.hours * rate
        if cost > left and may_spend:
            choice = Choice(backend=backend, gpu=gpu, cost=cost, unit=unit + " (PAID beyond credit)",
                            provider_id=gpu_entry.get("provider_id", ""),
                            pricing="estimated", memory=mem_state, freshness=freshness, evidence=ev)
            return choice, tier, None, {
                "backend": backend, "category": "selected", "reason": "",
                "permanent": False, "freshness": freshness, "evidence": ev,
            }
        if cost > amount:
            budget_skips.append(("budget",
                                 f"needs {cost:.1f} {unit}, more than the whole budget of {amount}",
                                 PERMANENT, freshness, ev))
            continue
        if cost > left:
            budget_skips.append(("budget",
                                 f"needs {cost:.1f} {unit}, only {max(left, 0):.1f} of {amount} left",
                                 FOR_NOW, freshness, ev))
            continue
        choice = Choice(backend=backend, gpu=gpu, cost=cost, unit=unit,
                        provider_id=gpu_entry.get("provider_id", ""),
                        pricing="estimated", memory=mem_state, freshness=freshness, evidence=ev)
        return choice, tier, None, {
            "backend": backend, "category": "selected", "reason": "",
            "permanent": False, "freshness": freshness, "evidence": ev,
        }

    # All eligible GPUs were blocked by budget or unknown pricing.
    for info in budget_skips:
        if not info[2]:
            cat, reason, perm, freshness, ev = info
            return None, None, reason, {
                "backend": backend, "category": cat, "reason": reason,
                "permanent": perm, "freshness": freshness, "evidence": ev,
            }
    cat, reason, perm, freshness, ev = budget_skips[0]
    return None, None, reason, {
        "backend": backend, "category": cat, "reason": reason,
        "permanent": perm, "freshness": freshness, "evidence": ev,
    }


def candidates(cfg, req):
    return [req.backend] if req.backend else list(cfg["order"])


def plan(conn, cfg, req, now=None):
    """Read-only routing plan. Never provisions any backend resource."""
    now = now or time.time()
    result = Plan(choice=None)
    fallback = None

    for backend in candidates(cfg, req):
        if backend in req.exclude:
            reason = f"refused this job {MAX_SUBMIT_FAILURES} times"
            result.skipped.append((backend, reason))
            result.impossible.append(backend)
            result.details.append({"backend": backend, "category": "cooldown", "reason": reason,
                                   "permanent": PERMANENT, "freshness": "live", "evidence": ""})
            continue
        if req.wait.get(backend, 0) > 0:
            reason = f"refused this job; retry in {req.wait[backend] / 60:.0f} min"
            result.skipped.append((backend, reason))
            result.details.append({"backend": backend, "category": "cooldown", "reason": reason,
                                   "permanent": FOR_NOW, "freshness": "live", "evidence": ""})
            continue
        choice, tier, reason, detail = check_backend(conn, cfg, backend, req, now=now)
        if choice is not None:
            if tier in (0, 1):
                result.choice = choice
                result.details.append(detail)
                return result
            # tier == 2: freshly observed only smaller variants so far; keep as
            # fallback in case no later backend has a verified/unobserved match.
            if fallback is None:
                fallback = (choice, detail)
            else:
                result.details.append(detail)
            continue
        result.skipped.append((backend, reason))
        result.details.append(detail)
        if detail["permanent"]:
            result.impossible.append(backend)

    if fallback is not None:
        result.choice, detail = fallback
        result.details.append(detail)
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
