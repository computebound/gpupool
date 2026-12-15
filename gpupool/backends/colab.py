"""Google Colab through the official Colab CLI (`pip install google-colab-cli`).

Supported GPU accelerators are discovered read-only from `colab new --help`
rather than hardcoded as routing authorities. Because Colab does not expose
exact VRAM variants before allocation (e.g. A100 40 GB vs 80 GB), the runner
verifies allocated device identity and free VRAM before running user code.

Google AI Pro has no background execution, so a local driver process holds
the session open: new session -> upload bundle -> verify & exec runner ->
download outputs -> stop.
"""

import re
import sys
import tarfile
import time
from pathlib import Path

from .common import (BackendError, driver_ended_at, driver_log, driver_status, job_dir, kill_driver,
                     load_outcome, load_spec, make_bundle, parse_device_probe, run, runner_source,
                     save_outcome, save_spec, spawn_driver)


REMOTE_BUNDLE = "/content/gpupool_bundle.tar.gz"
REMOTE_OUTPUTS = "/content/gpupool_outputs.tar.gz"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
SECRET_RE = re.compile(r"(bearer\s+\S+|ya29\.\S+|https?://\S+token=\S+)", re.IGNORECASE)

AUTH_MARKERS = (
    "authorize", "authorization", "not logged in", "unauthenticated", "authentication",
    "invalid_grant", "oauth", "401", "403", "forbidden", "terms of service",
    "verify your account", "subscription", "not eligible", "unsupported gpu",
    "invalid gpu", "billing", "insufficient compute units", "out of compute units",
    "entitlement", "rejected accelerator",
)
CAPACITY_MARKERS = (
    "503", "service unavailable", "no gpu", "cannot connect to gpu", "usage limit",
    "too many sessions", "capacity", "resource exhausted", "429", "try again later",
    "unable to assign", "could not assign", "no backend", "temporarily unavailable",
)

_discover_cache = {"at": 0.0, "result": None}
_balance_cache = {"at": 0.0, "account": None, "result": None}
DISCOVER_CACHE_SECONDS = 300


def account_id(cfg):
    return cfg.get("colab", {}).get("account") or str(Path("~/.config/colab-cli").expanduser())


def clear_discovery_cache():
    _discover_cache.update(at=0.0, result=None)
    _balance_cache.update(at=0.0, account=None, result=None)


def parse_usage_output(text):
    """Parse `colab usage` output into balance, usage_rate_per_hour, active_assignments."""
    clean = ANSI_RE.sub("", str(text or ""))
    bal_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", clean, re.IGNORECASE)
    rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", clean, re.IGNORECASE)
    act_m = re.search(r"Active assignments:\s*([0-9]+)", clean, re.IGNORECASE)
    if not bal_m:
        return None
    return {
        "remaining": float(bal_m.group(1)),
        "usage_rate_per_hour": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(act_m.group(1)) if act_m else None,
    }


def balance(cfg, force=False, now=None):
    """Read-only compute-unit balance from `colab usage` (never allocates a GPU)."""
    acct = account_id(cfg)
    now = now or time.time()
    ttl = cfg.get("server", {}).get("balance_ttl_seconds", 120)
    if (not force and _balance_cache["result"] is not None
            and _balance_cache["account"] == acct):
        age = now - _balance_cache["at"]
        cached = dict(_balance_cache["result"])
        cached["freshness"] = "cached" if age <= ttl else "stale"
        if age <= ttl:
            return cached

    supports = {"balance": True, "usage": False, "reset": False, "expiration": False}
    try:
        out = run(["colab", "usage"], timeout=30)
        parsed = parse_usage_output(out)
        if parsed is None:
            raise BackendError(f"unexpected colab usage output: {sanitize_reason(out)}")
    except BackendError as err:
        reason = sanitize_reason(err)
        result = {
            "backend": "colab", "account": acct, "source": "colab usage",
            "unit": "units", "status": "unknown", "supports": supports,
            "remaining": None, "used": None, "total": None, "billed_cost": None,
            "usage_rate_per_hour": None, "active_assignments": None,
            "resets_at": None, "expires_at": None,
            "observed_at": now, "freshness": "unknown", "error": reason,
        }
        return result

    rem = parsed["remaining"]
    result = {
        "backend": "colab",
        "account": acct,
        "source": "colab usage",
        "unit": "units",
        "status": "zero" if rem <= 0 else "known",
        "supports": supports,
        "remaining": round(rem, 4),
        "used": None,
        "total": None,
        "billed_cost": None,
        "usage_rate_per_hour": parsed["usage_rate_per_hour"],
        "active_assignments": parsed["active_assignments"],
        "resets_at": None,
        "expires_at": None,
        "observed_at": now,
        "freshness": "live",
        "error": None,
    }
    _balance_cache.update(at=now, account=acct, result=result)
    return result


def parse_supported_gpus(help_text):
    """Extract GPU tokens from `colab new --help` (read-only), handling wrapped lines."""
    clean = ANSI_RE.sub("", str(help_text or ""))
    # Strip box-drawing borders from Rich/Typer help tables.
    clean = re.sub(r"[│╭╮╰╯─]+", " ", clean)
    flat = " ".join(clean.split())
    match = re.search(r"--gpu\b.*?Supported:\s*([A-Za-z0-9_,\s-]+?)\.", flat)
    if not match:
        return []
    tokens = []
    for raw in match.group(1).split(","):
        tok = raw.strip()
        if tok and re.fullmatch(r"[A-Za-z0-9_-]+", tok):
            tokens.append(tok)
    return tokens


def discover(cfg):
    """Read-only discovery of Colab CLI GPU accelerators (never allocates a GPU)."""
    acct = account_id(cfg)
    now = time.time()
    if _discover_cache["result"] is not None and now - _discover_cache["at"] < DISCOVER_CACHE_SECONDS:
        cached = dict(_discover_cache["result"])
        cached["account"] = acct
        cached["freshness"] = "cached"
        return cached

    rates = cfg.get("colab", {}).get("rate", {})
    configured_gpus = cfg.get("colab", {}).get("gpus", {})
    try:
        out = run(["colab", "new", "--help"], timeout=30)
        tokens = parse_supported_gpus(out)
        error = None
        error_kind = None
        source = "cli_help"
    except BackendError as err:
        tokens = []
        error = sanitize_reason(err)
        error_kind = "unreachable"
        source = "cli_help"

    seen = {}
    for tok in tokens:
        name = tok.lower()
        seen[name] = {
            "name": name,
            "provider_id": tok,
            "vram_gb": None,           # Colab does not expose VRAM variant before allocation
            "vram_free_gb": None,
            "vram_source": "unknown",
            "rate": rates.get(name),
            "eligible": "unknown",
            "evidence": f"colab new --help advertises {tok}; VRAM and account eligibility unverified",
        }
    for name in configured_gpus:
        low = name.lower()
        if low not in seen:
            seen[low] = {
                "name": low,
                "provider_id": name.upper(),
                "vram_gb": None,
                "vram_free_gb": None,
                "vram_source": "unknown",
                "rate": rates.get(low),
                "eligible": "unknown",
                "evidence": f"configured in [colab].gpus as {name}; VRAM unverified",
            }

    result = {
        "backend": "colab",
        "account": acct,
        "source": source,
        "freshness": "live" if tokens else "unknown",
        "observed_at": now if tokens else None,
        "gpus": list(seen.values()),
        "error": error if not seen else None,
        "error_kind": error_kind if not seen else None,
    }
    _discover_cache.update(at=now, result=result)
    return result


def session_name(job_id):
    return f"gp-{job_id}"


def remote_ref(cfg, job_id):
    return session_name(job_id)


def sanitize_reason(text, max_len=180):
    """Extract a single clean, redacted summary line from CLI output."""
    cleaned = ANSI_RE.sub("", str(text or ""))
    cleaned = SECRET_RE.sub("<redacted>", cleaned)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return "unknown error"
    chosen = lines[0]
    if chosen.startswith("command failed (") and len(lines) > 1:
        chosen = lines[-1]
    chosen = " ".join(chosen.split())
    return chosen[:max_len]


def classify_allocate_error(text):
    """Classify a `colab new` failure as 'auth', 'capacity', or 'uncertain'."""
    lower = str(text or "").lower()
    if any(marker in lower for marker in AUTH_MARKERS):
        return "auth"
    if any(marker in lower for marker in CAPACITY_MARKERS):
        return "capacity"
    return "uncertain"


def reconcile_session(session):
    """Check whether `session` exists on Colab and stop it if needed.

    Returns (existed, cleanup_error):
      existed       - True if the session was seen (or listing failed so we cannot prove absence),
                      False only when `colab sessions` succeeded and did not list `session`.
      cleanup_error - sanitized error string if stopping failed, else None.
    """
    try:
        listing = run(["colab", "sessions"], timeout=60)
        present = any(session in line for line in listing.splitlines())
    except BackendError as err:
        present = None
        list_err = sanitize_reason(err)
    else:
        list_err = None

    if present is False:
        return False, None

    cleanup_error = None
    try:
        run(["colab", "stop", "-s", session], timeout=120)
    except BackendError as err:
        cleanup_error = sanitize_reason(err)

    if present is None:
        detail = f"could not list sessions ({list_err})"
        cleanup_error = f"{detail}; stop failed: {cleanup_error}" if cleanup_error else detail
        return True, cleanup_error
    return True, cleanup_error


def handle_allocate_failure(job_id, session, gpu, err):
    """Classify and reconcile a `colab new` failure, writing driver.outcome."""
    reason = sanitize_reason(err)
    category = classify_allocate_error(err)

    if category == "auth":
        print(f"[gpupool] Colab auth/setup error for {gpu}: {reason}", flush=True)
        save_outcome(job_id, {
            "kind": "refused",
            "category": "auth",
            "phase": "allocate",
            "gpu": gpu,
            "permanent": True,
            "reason": reason,
        })
        return 1

    if category == "capacity":
        print(f"[gpupool] Colab capacity unavailable for {gpu}: {reason}", flush=True)
        save_outcome(job_id, {
            "kind": "refused",
            "category": "capacity",
            "phase": "allocate",
            "gpu": gpu,
            "permanent": False,
            "reason": reason,
        })
        return 1

    print(f"[gpupool] Colab allocate uncertain for {gpu}: {reason}; reconciling {session}", flush=True)
    existed, cleanup_error = reconcile_session(session)
    if not existed and not cleanup_error:
        save_outcome(job_id, {
            "kind": "refused",
            "category": "uncertain_absent",
            "phase": "allocate",
            "gpu": gpu,
            "permanent": False,
            "reason": f"allocation failed (confirmed no session): {reason}",
        })
        return 1

    outcome = {
        "kind": "failed",
        "category": "uncertain",
        "phase": "allocate",
        "gpu": gpu,
        "reason": f"allocate failed on {gpu} (session state unconfirmed or created): {reason}",
    }
    if cleanup_error:
        outcome["cleanup_error"] = cleanup_error
    save_outcome(job_id, outcome)
    return 1


def submit(cfg, job_id, gpu, workdir, script, args, pip, hours, vram=0, provider_id=""):
    folder = job_dir(job_id)
    (folder / "bundle.tar.gz").write_bytes(make_bundle(workdir))
    save_spec(job_id, {"gpu": gpu, "provider_id": provider_id or gpu.upper(),
                       "script": script, "args": list(args), "pip": list(pip),
                       "hours": hours, "vram": vram})
    spawn_driver(job_id, [sys.executable, "-m", "gpupool.backends.colab", job_id])
    return session_name(job_id)


def drive(job_id):
    """Blocking. Runs inside the background driver process."""
    spec = load_spec(job_id)
    folder = job_dir(job_id)
    session = session_name(job_id)
    gpu = spec["gpu"]
    gpu_flag = spec.get("provider_id") or gpu.upper()

    runner = runner_source("/content/src", "/content/outputs", spec["script"], spec["args"],
                           spec["pip"], bundle_path=REMOTE_BUNDLE, exit_with_code=False,
                           stream_output=True, min_vram_gb=spec.get("vram", 0))
    runner += (
        "if _gpupool_ok:\n"
        "    with tarfile.open('" + REMOTE_OUTPUTS + "', 'w:gz') as t:\n"
        "        t.add(OUT, arcname='.')\n"
    )
    (folder / "runner.py").write_text(runner)

    print(f"[gpupool] starting Colab session {session} on {gpu_flag}", flush=True)
    try:
        run(["colab", "new", "-s", session, "--gpu", gpu_flag], capture=False, timeout=None)
    except BackendError as err:
        return handle_allocate_failure(job_id, session, gpu, err)

    exit_code = 1
    phase = "upload"
    outcome = None
    cleanup_error = None
    try:
        run(["colab", "upload", "-s", session, str(folder / "bundle.tar.gz"), REMOTE_BUNDLE],
            capture=False, timeout=None)
        phase = "exec"
        # `colab exec` gives up after --timeout seconds without output (30 by
        # default). Allow a silence as long as the whole job's time estimate.
        silence = int(spec.get("hours", 1.0) * 3600 * 1.5) + 600
        output = run(["colab", "exec", "-s", session, "-f", str(folder / "runner.py"),
                      "--timeout", str(silence)], check=False, timeout=None)
        print(output, flush=True)
        device, insufficient = parse_device_probe(output)
        if insufficient is not None:
            exit_code = 74
            avail = insufficient.get("free_gb") if insufficient.get("free_gb") is not None else insufficient.get("total_gb")
            dev_name = insufficient.get("name", "unknown")
            req_gb = insufficient.get("required_gb", spec.get("vram", 0))
            outcome = {
                "kind": "insufficient_vram",
                "phase": "verify",
                "gpu": gpu,
                "device": device or insufficient,
                "required_gb": req_gb,
                "reason": (f"allocated {dev_name} has {avail} GB available "
                           f"(< {req_gb} GB requested); user code not started"),
            }
        else:
            parsed = None
            for line in output.splitlines():
                if line.startswith("GPUPOOL_EXIT="):
                    parsed = int(line.split("=", 1)[1])
            if parsed is None:
                outcome = {
                    "kind": "failed",
                    "phase": "exec",
                    "gpu": gpu,
                    "reason": "exec failed: no GPUPOOL_EXIT marker in runner output",
                }
            else:
                exit_code = parsed
                if exit_code == 0:
                    outcome = {"kind": "done", "phase": "exec", "gpu": gpu, "exit_code": 0}
                else:
                    outcome = {
                        "kind": "failed",
                        "phase": "exec",
                        "gpu": gpu,
                        "exit_code": exit_code,
                        "reason": f"exec failed (exit {exit_code})",
                    }
            if device is not None:
                outcome["device"] = device
            phase = "download"
            try:
                run(["colab", "download", "-s", session, REMOTE_OUTPUTS, str(folder / "outputs.tar.gz")],
                    capture=False, timeout=None)
            except BackendError as dl_err:
                print(f"[gpupool] output download failed: {dl_err}", flush=True)
    except BackendError as err:
        outcome = {
            "kind": "failed",
            "phase": phase,
            "gpu": gpu,
            "reason": f"{phase} failed on {gpu}: {sanitize_reason(err)}",
        }
    finally:
        print(f"[gpupool] stopping Colab session {session}", flush=True)
        try:
            run(["colab", "stop", "-s", session], capture=False, timeout=120)
        except BackendError as stop_err:
            cleanup_error = sanitize_reason(stop_err)
            print(f"[gpupool] stopping Colab session {session} failed: {cleanup_error}", flush=True)

    outcome = outcome or {"kind": "failed", "phase": phase, "gpu": gpu, "reason": f"{phase} failed"}
    if cleanup_error:
        outcome["cleanup_error"] = cleanup_error
    save_outcome(job_id, outcome)
    return exit_code


def status(cfg, job):
    state = driver_status(job["id"])
    if state == "lost":
        run(["colab", "stop", "-s", job["remote_ref"]], check=False, timeout=120)
        return "failed"
    return state


def outcome_detail(cfg, job):
    """Structured outcome from the driver, if available."""
    return load_outcome(job["id"])


def ended_at(cfg, job):
    return driver_ended_at(job["id"])


def logs(cfg, job, tail=100):
    return driver_log(job["id"], tail)


def fetch(cfg, job, dest):
    archive = job_dir(job["id"]) / "outputs.tar.gz"
    if not archive.exists():
        raise BackendError("no outputs yet; the job has not finished or wrote nothing")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    return dest


def cancel(cfg, job):
    kill_driver(job["id"])
    run(["colab", "stop", "-s", job["remote_ref"]], check=False, timeout=120)


if __name__ == "__main__":
    sys.exit(drive(sys.argv[1]))
