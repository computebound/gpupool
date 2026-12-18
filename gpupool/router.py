"""Pick a backend and GPU for a job using direct provider capability discovery,
direct provider balances/quotas, explicit user caps, and scoped observations.

Planning and budget checks are strictly read-only: they never allocate GPUs
or start paid sessions, and they report source, units, timestamps, freshness,
uncertainty, and which constraint limited a decision.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import ledger
from .backends import BACKENDS, BackendError, get_backend, is_peer
from .config import backend_section, user_cap_of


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
    allowed_backends: list | None = None          # optional per-client/hop allowlist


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
    constraint: str = ""           # which budget/availability constraint governs this choice


@dataclass
class Plan:
    choice: Choice | None
    skipped: list = field(default_factory=list)   # (backend, reason)
    impossible: list = field(default_factory=list)
    details: list = field(default_factory=list)


def observation_ttl(cfg):
    return cfg.get("server", {}).get("observation_ttl_seconds", 86400)


def balance_ttl(cfg):
    return cfg.get("server", {}).get("balance_ttl_seconds", 120)


def _iso_past(iso_str, now):
    if not iso_str:
        return False
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return now >= dt.timestamp()
    except ValueError:
        return False


def _iso_ts(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def discover_backend(cfg, backend):
    """Ask a backend for its read-only capability report."""
    mod = get_backend(backend)
    fn = getattr(mod, "discover", None)
    if fn is not None:
        try:
            return fn(cfg)
        except BackendError as err:
            return {"backend": backend, "account": "default", "source": "discover",
                    "freshness": "unknown", "observed_at": None, "gpus": [],
                    "error": str(err).splitlines()[0], "error_kind": "unreachable"}

    section = backend_section(cfg, backend)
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
            "evidence": "backend fallback",
        })
    return {"backend": backend, "account": "default", "source": "fallback",
            "freshness": "unknown", "observed_at": None, "gpus": gpus,
            "error": None, "error_kind": None}


def provider_balance(cfg, backend, force=False, now=None, refresh_if_stale=False):
    """Read-only balance/quota reading from a backend, with staleness & expiry checks."""
    now = now or time.time()
    mod = get_backend(backend)
    fn = getattr(mod, "balance", None)
    if fn is None:
        return {
            "backend": backend, "account": "default", "source": "none",
            "unit": backend_section(cfg, backend).get("unit") or "units",
            "status": "unsupported", "supports": {"balance": False, "usage": False, "reset": False, "expiration": False},
            "remaining": None, "used": None, "total": None, "billed_cost": None,
            "resets_at": None, "expires_at": None, "observed_at": now,
            "freshness": "unknown", "error": "backend does not implement balance()",
        }

    def _call(do_force):
        try:
            return fn(cfg, force=do_force, now=now)
        except TypeError:
            try:
                return fn(cfg, force=do_force)
            except TypeError:
                return fn(cfg)

    try:
        reading = dict(_call(force))
    except BackendError as err:
        return {
            "backend": backend, "account": "default", "source": backend,
            "unit": cfg.get(backend, {}).get("unit") or "units",
            "status": "unknown", "supports": {},
            "remaining": None, "used": None, "total": None, "billed_cost": None,
            "resets_at": None, "expires_at": None, "observed_at": now,
            "freshness": "unknown", "error": str(err).splitlines()[0],
        }

    # Check if a cached reading is stale or past its reset timestamp.
    obs_at = reading.get("observed_at")
    ttl = balance_ttl(cfg)
    past_reset = _iso_past(reading.get("resets_at"), now)
    is_stale = (obs_at is not None and (now - obs_at) > ttl) or past_reset
    if is_stale and (force or refresh_if_stale) and reading.get("status") not in ("not_applicable",):
        try:
            reading = dict(_call(True))
            obs_at = reading.get("observed_at")
            past_reset = _iso_past(reading.get("resets_at"), now)
            is_stale = (obs_at is not None and (now - obs_at) > ttl) or past_reset
        except BackendError as err:
            reading["error"] = str(err).splitlines()[0]
            reading["status"] = "unknown"

    if is_stale and reading.get("status") in ("known", "zero"):
        reading["freshness"] = "stale"
        reading["status"] = "stale"

    # Check explicit credit expiration.
    if _iso_past(reading.get("expires_at"), now) and reading.get("status") in ("known", "zero", "stale"):
        reading["expired"] = True
        reading["remaining"] = 0.0
        reading["status"] = "zero"

    return reading


def _effective_rates(cfg, backend, discovery=None):
    rates = dict(backend_section(cfg, backend).get("rate", {}))
    if discovery:
        for entry in discovery.get("gpus", []):
            if entry.get("rate") is not None and entry["name"] not in rates:
                rates[entry["name"]] = entry["rate"]
    return rates


def evaluate_budget(conn, cfg, backend, force=False, now=None, discovery=None, refresh_if_stale=False):
    """Combine direct provider balance, explicit user cap, local spend, and
    non-double-counted reservations into a single transparent budget view."""
    now = now or time.time()
    bal = provider_balance(cfg, backend, force=force, now=now, refresh_if_stale=refresh_if_stale)
    rates = _effective_rates(cfg, backend, discovery)
    running = len(ledger.running_jobs(conn, backend))
    full_held = ledger.reserved(conn, backend, rates)

    status = bal.get("status", "unknown")
    unit = bal.get("unit") or "units"
    obs_at = bal.get("observed_at")

    # For unmetered self-hosted hardware (e.g. spark), monetary balance is N/A.
    if status == "not_applicable":
        return {
            "backend": backend,
            "unit": unit,
            "status": "not_applicable",
            "monetary_balance": "not_applicable",
            "source": bal.get("source", ""),
            "freshness": bal.get("freshness", "live"),
            "observed_at": _iso_ts(obs_at),
            "supports": bal.get("supports", {}),
            "devices": bal.get("devices", []),
            "provider_remaining": None,
            "provider_used": None,
            "provider_total": None,
            "billed_cost": None,
            "local_used": 0.0,
            "held_by_running": 0.0,
            "pending_unbilled": 0.0,
            "user_cap": None,
            "user_cap_period": None,
            "user_cap_left": None,
            "provider_left": None,
            "left": None,
            "limiting_constraint": "not_applicable",
            "running": running,
            "error": bal.get("error"),
        }

    # Unbilled portion of active jobs not yet deducted from the provider's reading.
    as_of = obs_at if status in ("known", "zero") else None
    pending_unbilled = ledger.pending_reserved(conn, backend, rates, now=now, as_of=as_of)

    cap = user_cap_of(cfg, backend)
    cap_amount = cap[0] if cap else None
    cap_period = cap[2] if cap else None
    local_period = cap_period or backend_section(cfg, backend).get("cap_period") or "month"
    local_used = ledger.spent(conn, backend, local_period, now=now)

    provider_rem = bal.get("remaining")
    provider_used = bal.get("used")
    provider_total = bal.get("total")
    billed_cost = bal.get("billed_cost")

    # Separate constraints:
    # 1) Provider balance constraint (when provider directly reports balance)
    provider_left = None
    if status == "zero":
        provider_left = 0.0
    elif status == "known" and provider_rem is not None:
        provider_left = max(provider_rem - pending_unbilled, 0.0)

    # 2) Explicit user spending cap constraint (only when explicitly configured)
    # Use max(provider_used, local_used) + pending_unbilled so overlapping local
    # and provider usage is never double-counted.
    user_cap_left = None
    if cap_amount is not None:
        counted_used = max(provider_used or 0.0, local_used)
        user_cap_left = max(cap_amount - counted_used - pending_unbilled, 0.0)

    # Determine tighter applicable constraint
    eff_left = None
    limiting = None
    if status == "zero":
        eff_left = 0.0
        limiting = "provider_expired" if bal.get("expired") else "provider_zero"
    elif status == "known" and provider_left is not None:
        if user_cap_left is not None and user_cap_left < provider_left:
            eff_left = user_cap_left
            limiting = "user_cap"
        else:
            eff_left = provider_left
            limiting = "provider_balance"
    elif status == "unsupported":
        if user_cap_left is not None and not (billed_cost and billed_cost > 0):
            eff_left = user_cap_left
            limiting = "user_cap"
        else:
            eff_left = None
            limiting = "provider_billed_overage" if (billed_cost and billed_cost > 0) else "provider_unsupported"
    elif status == "stale":
        eff_left = None
        limiting = "provider_stale"
    else:
        eff_left = None
        limiting = "provider_unknown"

    return {
        "backend": backend,
        "unit": unit,
        "status": status,
        "source": bal.get("source", ""),
        "freshness": bal.get("freshness", "unknown"),
        "observed_at": _iso_ts(obs_at),
        "supports": bal.get("supports", {}),
        "provider_remaining": round(provider_rem, 2) if provider_rem is not None else None,
        "provider_used": round(provider_used, 2) if provider_used is not None else None,
        "provider_total": round(provider_total, 2) if provider_total is not None else None,
        "billed_cost": round(billed_cost, 2) if billed_cost is not None else None,
        "credits_applied": round(bal["credits_applied"], 2) if bal.get("credits_applied") is not None else None,
        "usage_rate_per_hour": bal.get("usage_rate_per_hour"),
        "active_assignments": bal.get("active_assignments"),
        "resets_at": bal.get("resets_at"),
        "expires_at": bal.get("expires_at"),
        "expired": bool(bal.get("expired")),
        "local_used": round(local_used, 2),
        "held_by_running": round(full_held, 2),
        "pending_unbilled": round(pending_unbilled, 2),
        "user_cap": cap_amount,
        "user_cap_period": cap_period,
        "user_cap_left": round(user_cap_left, 2) if user_cap_left is not None else None,
        "provider_left": round(provider_left, 2) if provider_left is not None else None,
        "left": round(eff_left, 2) if eff_left is not None else None,
        "limiting_constraint": limiting,
        "running": running,
        "error": bal.get("error"),
    }


def remaining(conn, cfg, backend, force=False, now=None):
    """Effective remaining balance under the tighter applicable constraint,
    or float('inf') for unmetered backends, or None if unverified."""
    view = evaluate_budget(conn, cfg, backend, force=force, now=now)
    if view["status"] == "not_applicable":
        return float("inf")
    return view["left"]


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
    section = backend_section(cfg, backend)
    rates = section.get("rate", {})
    account = discovery.get("account", "default")
    advertised = list(discovery.get("gpus", []))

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

    for info in skip_reasons:
        if not info[2]:
            return [], info
    return [], skip_reasons[0]


PERMANENT = True     # the job as asked can never run here
FOR_NOW = False      # it may fit later (busy, budget used up, host down, unknown pricing)


def check_backend(conn, cfg, backend, req, now=None, refresh_balances=False):
    """Return (Choice, tier, None, detail) if the backend fits,
    else (None, None, reason, detail)."""
    now = now or time.time()
    section = backend_section(cfg, backend)
    if is_peer(backend) and not section:
        return None, None, f"peer '{backend}' not configured", {
            "backend": backend, "category": "disabled", "reason": f"peer '{backend}' not configured",
            "permanent": PERMANENT, "freshness": "live", "evidence": "missing [peers.<name>]",
            "constraint": "disabled",
        }
    if not section.get("enabled", True):
        return None, None, "disabled in config", {
            "backend": backend, "category": "disabled", "reason": "disabled in config",
            "permanent": PERMANENT, "freshness": "live", "evidence": "enabled = false",
            "constraint": "disabled",
        }

    max_hours = section.get("max_session_hours")
    if max_hours and req.hours > max_hours:
        reason = f"job needs {req.hours}h, sessions cap at {max_hours}h"
        return None, None, reason, {
            "backend": backend, "category": "session_cap", "reason": reason,
            "permanent": PERMANENT, "freshness": "live", "evidence": f"max_session_hours = {max_hours}",
            "constraint": "session_cap",
        }

    if backend == "spark":
        busy = len(ledger.running_jobs(conn, "spark"))
        if busy >= section["max_concurrent"]:
            reason = f"busy: {busy} job(s) running"
            return None, None, reason, {
                "backend": backend, "category": "capacity", "reason": reason,
                "permanent": FOR_NOW, "freshness": "live", "evidence": f"max_concurrent = {section['max_concurrent']}",
                "constraint": "concurrency",
            }

    discovery = discover_backend(cfg, backend)
    if discovery.get("error") and not discovery.get("gpus") and not discovery.get("accepts_dynamic_gpu"):
        kind = discovery.get("error_kind") or "unreachable"
        perm = PERMANENT if kind in ("unsupported_hardware", "account_restriction") else FOR_NOW
        return None, None, discovery["error"], {
            "backend": backend, "category": kind, "reason": discovery["error"],
            "permanent": perm, "freshness": discovery.get("freshness", "unknown"),
            "evidence": discovery.get("source", ""), "constraint": kind,
        }

    eligible, skip_info = _evaluate_gpu_candidates(conn, cfg, backend, discovery, req, now)
    if not eligible:
        cat, reason, perm, freshness, ev = skip_info
        return None, None, reason, {
            "backend": backend, "category": cat, "reason": reason,
            "permanent": perm, "freshness": freshness, "evidence": ev, "constraint": cat,
        }

    bview = evaluate_budget(conn, cfg, backend, force=False, now=now,
                            discovery=discovery, refresh_if_stale=refresh_balances)
    bstatus = bview["status"]
    unit = bview["unit"]
    limiting = bview["limiting_constraint"]

    # Unmetered / self-hosted backend
    if bstatus == "not_applicable":
        tier, gpu_entry, mem_state, freshness, ev = eligible[0]
        choice = Choice(backend=backend, gpu=gpu_entry["name"], cost=0.0, unit="free",
                        provider_id=gpu_entry.get("provider_id", ""),
                        pricing="free", memory=mem_state, freshness=freshness,
                        evidence=ev, constraint="not_applicable")
        return choice, tier, None, {
            "backend": backend, "category": "selected", "reason": "",
            "permanent": False, "freshness": freshness, "evidence": ev,
            "constraint": "not_applicable",
        }

    may_spend = (backend == "modal" or section.get("paid_overage", False)) and (
        req.allow_spend or section.get("allow_spend", False)
    )
    eff_left = bview["left"]
    user_cap = bview["user_cap"]
    user_cap_left = bview["user_cap_left"]
    prov_total = bview["provider_total"]

    # Unverified / stale / unsupported provider balance (when not covered by explicit user cap or allow_spend)
    if eff_left is None and not may_spend:
        if limiting == "provider_billed_overage":
            reason = (f"provider already reports billed usage ({bview['billed_cost']:.2f} {unit}); "
                      "pass --allow-spend to authorize paid usage")
        elif bstatus == "unsupported":
            usage_note = f" (provider usage: {bview['provider_used']:.2f} {unit})" if bview["provider_used"] is not None else ""
            reason = (f"provider does not expose remaining balance{usage_note}; "
                      "set explicit spend_cap or pass --allow-spend")
        elif bstatus == "stale":
            reason = f"provider balance reading is stale ({bview['source']}); refresh required before dispatch"
        else:
            err_note = f": {bview['error']}" if bview.get("error") else ""
            reason = f"provider balance unavailable ({bview['source']}{err_note}); cannot verify credits"
        return None, None, reason, {
            "backend": backend, "category": "budget_unverified", "reason": reason,
            "permanent": FOR_NOW, "freshness": bview["freshness"],
            "evidence": f"{bview['source']} status={bstatus}", "constraint": limiting,
        }

    budget_skips = []
    for tier, gpu_entry, mem_state, freshness, ev in eligible:
        gpu = gpu_entry["name"]
        rate = gpu_entry.get("rate")

        if rate is None:
            if backend == "modal" and not may_spend:
                budget_skips.append(("unknown_pricing",
                                     f"unknown pricing for {backend}/{gpu} (set rate in config or pass --allow-spend)",
                                     FOR_NOW, freshness, ev, "unknown_pricing"))
                continue
            if eff_left is not None and eff_left <= 0 and not may_spend:
                why = "provider credits expired" if bview["expired"] else f"{limiting}: 0 {unit} remaining"
                budget_skips.append(("budget", why, FOR_NOW, bview["freshness"], ev, limiting))
                continue
            note = f"{ev}; pricing unknown; balance={eff_left} {unit} ({limiting})"
            choice = Choice(backend=backend, gpu=gpu, cost=None,
                            unit=unit + (" (PAID, rate unknown)" if may_spend and (eff_left is None or eff_left <= 0) else " (rate unknown)"),
                            provider_id=gpu_entry.get("provider_id", ""),
                            pricing="unknown", memory=mem_state, freshness=freshness,
                            evidence=note, constraint=limiting)
            return choice, tier, None, {
                "backend": backend, "category": "selected", "reason": "",
                "permanent": False, "freshness": freshness, "evidence": note, "constraint": limiting,
            }

        cost = req.hours * rate

        # Check explicit user cap first if it would be exceeded (even with allow_spend if user explicitly capped it).
        if user_cap is not None and user_cap_left is not None:
            if cost > user_cap:
                budget_skips.append(("budget",
                                     f"user cap: needs {cost:.2f} {unit}, exceeds explicit spend_cap of {user_cap:.2f} {unit}",
                                     PERMANENT, bview["freshness"], ev, "user_cap"))
                continue
            if cost > user_cap_left and not (may_spend and limiting != "user_cap"):
                if cost > user_cap_left:
                    budget_skips.append(("budget",
                                         f"user cap: needs {cost:.2f} {unit}, only {user_cap_left:.2f} of {user_cap:.2f} {unit} left",
                                         FOR_NOW, bview["freshness"], ev, "user_cap"))
                    continue

        # Check provider balance constraint (if verified or expired/zero)
        if eff_left is None and may_spend:
            note = f"{ev}; paid overage authorized (--allow-spend)"
            choice = Choice(backend=backend, gpu=gpu, cost=cost, unit=unit + " (PAID)",
                            provider_id=gpu_entry.get("provider_id", ""),
                            pricing="estimated", memory=mem_state, freshness=freshness,
                            evidence=note, constraint="allow_spend")
            return choice, tier, None, {
                "backend": backend, "category": "selected", "reason": "",
                "permanent": False, "freshness": freshness, "evidence": note, "constraint": "allow_spend",
            }

        if eff_left is not None and cost > eff_left:
            if may_spend:
                note = f"{ev}; exceeds {limiting} ({eff_left:.2f} {unit} left), PAID authorized"
                choice = Choice(backend=backend, gpu=gpu, cost=cost, unit=unit + " (PAID beyond credit)",
                                provider_id=gpu_entry.get("provider_id", ""),
                                pricing="estimated", memory=mem_state, freshness=freshness,
                                evidence=note, constraint="allow_spend")
                return choice, tier, None, {
                    "backend": backend, "category": "selected", "reason": "",
                    "permanent": False, "freshness": freshness, "evidence": note, "constraint": "allow_spend",
                }
            if bview["expired"]:
                why = f"provider credits expired at {bview['expires_at']}"
                budget_skips.append(("budget", why, FOR_NOW, bview["freshness"], ev, "provider_expired"))
            elif prov_total is not None and cost > prov_total:
                why = f"provider quota: needs {cost:.2f} {unit}, exceeds total quota of {prov_total:.2f} {unit}"
                budget_skips.append(("budget", why, PERMANENT, bview["freshness"], ev, "provider_total"))
            else:
                why = f"{limiting}: needs {cost:.2f} {unit}, only {eff_left:.2f} {unit} left"
                budget_skips.append(("budget", why, FOR_NOW, bview["freshness"], ev, limiting))
            continue

        note = f"{ev}; {limiting}: {eff_left:.2f} {unit} available ({bview['freshness']})"
        choice = Choice(backend=backend, gpu=gpu, cost=cost, unit=unit,
                        provider_id=gpu_entry.get("provider_id", ""),
                        pricing="estimated", memory=mem_state, freshness=freshness,
                        evidence=note, constraint=limiting)
        return choice, tier, None, {
            "backend": backend, "category": "selected", "reason": "",
            "permanent": False, "freshness": freshness, "evidence": note, "constraint": limiting,
        }

    for info in budget_skips:
        if not info[2]:
            cat, reason, perm, freshness, ev, cons = info
            return None, None, reason, {
                "backend": backend, "category": cat, "reason": reason,
                "permanent": perm, "freshness": freshness, "evidence": ev, "constraint": cons,
            }
    cat, reason, perm, freshness, ev, cons = budget_skips[0]
    return None, None, reason, {
        "backend": backend, "category": cat, "reason": reason,
        "permanent": perm, "freshness": freshness, "evidence": ev, "constraint": cons,
    }


def candidates(cfg, req):
    if req.backend:
        pool = [req.backend]
    else:
        pool = list(cfg["order"])
    if req.allowed_backends is not None:
        allowed = set(req.allowed_backends)
        pool = [b for b in pool if b in allowed]
    return pool


def plan(conn, cfg, req, now=None, refresh_balances=False):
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
                                   "permanent": PERMANENT, "freshness": "live", "evidence": "",
                                   "constraint": "retry_cap"})
            continue
        if req.wait.get(backend, 0) > 0:
            reason = f"refused this job; retry in {req.wait[backend] / 60:.0f} min"
            result.skipped.append((backend, reason))
            result.details.append({"backend": backend, "category": "cooldown", "reason": reason,
                                   "permanent": FOR_NOW, "freshness": "live", "evidence": "",
                                   "constraint": "cooldown"})
            continue
        choice, tier, reason, detail = check_backend(
            conn, cfg, backend, req, now=now, refresh_balances=refresh_balances
        )
        if choice is not None:
            if tier in (0, 1):
                result.choice = choice
                result.details.append(detail)
                return result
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


def budget_rows(conn, cfg, force=False, now=None, allowed_backends=None):
    """One structured budget dict per backend in cfg['order'], reading directly
    from each provider and keeping provider balance, usage, local spend,
    reservations, and explicit user caps separate."""
    now = now or time.time()
    allowed = set(allowed_backends) if allowed_backends is not None else None
    rows = []
    for backend in cfg["order"]:
        if allowed is not None and backend not in allowed:
            continue
        if not backend_section(cfg, backend).get("enabled", True):
            continue
        rows.append(evaluate_budget(conn, cfg, backend, force=force, now=now))
    return rows
