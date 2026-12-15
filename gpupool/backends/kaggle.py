"""Kaggle kernels.

Accelerators are discovered read-only from `kaggle kernels push --help`
rather than hardcoded as routing authorities. Kaggle runs one file per
kernel, so we inline the work directory as a base64 tarball (limit ~900 KB;
put big data in a Kaggle dataset instead). Pushing the kernel starts the run.
Outputs written to GPUPOOL_OUTPUT_DIR land in /kaggle/working/outputs.

Kaggle has no cancel command: stop a run from the kernel's web page.
Logs are only available after the run ends.
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from .common import BackendError, encode, job_dir, make_bundle, run, runner_source


MAX_BUNDLE_BYTES = 900_000
_discover_cache = {"at": 0.0, "result": None}
_balance_cache = {"at": 0.0, "account": None, "result": None}
DISCOVER_CACHE_SECONDS = 300


def clear_discovery_cache():
    _discover_cache.update(at=0.0, result=None)
    _balance_cache.update(at=0.0, account=None, result=None)


def _parse_hours(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(value))
    return float(match.group(1)) if match else None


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


def parse_quota_json(text):
    """Parse `kaggle quota --format json` output and extract the GPU quota row."""
    data = json.loads(text)
    rows = data if isinstance(data, list) else [data]
    for row in rows:
        if str(row.get("resource", "")).upper() == "GPU":
            return {
                "used": _parse_hours(row.get("used")),
                "remaining": _parse_hours(row.get("remaining")),
                "total": _parse_hours(row.get("total")),
                "resets_at": row.get("refreshAt") or row.get("resets_at"),
            }
    return None


def balance(cfg, force=False, now=None):
    """Read-only GPU quota from `kaggle quota --format json` (never starts a kernel)."""
    acct = account_id(cfg)
    now = now or time.time()
    ttl = cfg.get("server", {}).get("balance_ttl_seconds", 120)
    if (not force and _balance_cache["result"] is not None
            and _balance_cache["account"] == acct):
        cached = dict(_balance_cache["result"])
        expired_reset = _iso_past(cached.get("resets_at"), now)
        age = now - _balance_cache["at"]
        if age <= ttl and not expired_reset:
            cached["freshness"] = "cached"
            return cached

    supports = {"balance": True, "usage": True, "reset": True, "expiration": False}
    try:
        out = run(["kaggle", "quota", "--format", "json"], timeout=30)
        parsed = parse_quota_json(out)
        if parsed is None or parsed["remaining"] is None:
            raise BackendError(f"no GPU row in kaggle quota output")
    except (BackendError, ValueError) as err:
        msg = str(err).splitlines()[0] if str(err) else type(err).__name__
        return {
            "backend": "kaggle", "account": acct, "source": "kaggle quota",
            "unit": "hours", "status": "unknown", "supports": supports,
            "remaining": None, "used": None, "total": None, "billed_cost": None,
            "resets_at": None, "expires_at": None,
            "observed_at": now, "freshness": "unknown", "error": msg,
        }

    rem = parsed["remaining"]
    result = {
        "backend": "kaggle",
        "account": acct,
        "source": "kaggle quota",
        "unit": "hours",
        "status": "zero" if rem <= 0 else "known",
        "supports": supports,
        "remaining": round(rem, 4),
        "used": round(parsed["used"], 4) if parsed["used"] is not None else None,
        "total": round(parsed["total"], 4) if parsed["total"] is not None else None,
        "billed_cost": None,
        "resets_at": parsed["resets_at"],
        "expires_at": None,
        "observed_at": now,
        "freshness": "live",
        "error": None,
    }
    _balance_cache.update(at=now, account=acct, result=result)
    return result


def username(cfg):
    name = cfg["kaggle"].get("username") or os.environ.get("KAGGLE_USERNAME", "")
    if name:
        return name
    creds = Path("~/.kaggle/kaggle.json").expanduser()
    if creds.exists():
        return json.loads(creds.read_text())["username"]
    raise BackendError("Kaggle username unknown: set kaggle.username in config or create ~/.kaggle/kaggle.json")


def account_id(cfg):
    try:
        return username(cfg)
    except BackendError:
        return "default"


def normalize_accelerator_name(accel):
    """Short alias for Kaggle accelerator names (e.g. 'NvidiaTeslaT4' -> 't4')."""
    text = str(accel or "").strip()
    low = text.lower()
    for prefix in ("nvidiatesla", "nvidia"):
        if low.startswith(prefix) and len(low) > len(prefix):
            return low[len(prefix):]
    return low


def parse_help_accelerators(help_text):
    """Extract non-retired NVIDIA accelerator tokens from `kaggle kernels push --help`."""
    flat = " ".join(str(help_text or "").split())
    # Ignore sentences describing retired accelerators (e.g. "Retired accelerators such as 'NvidiaTeslaP100'").
    flat = re.sub(r"Retired accelerators[^.]*\.", "", flat, flags=re.IGNORECASE)
    found = []
    for tok in re.findall(r"\b(Nvidia[A-Za-z0-9]+)\b", flat):
        if tok not in found:
            found.append(tok)
    return found


def discover(cfg):
    """Read-only discovery of Kaggle accelerators from CLI help and optional config."""
    acct = account_id(cfg)
    now = time.time()
    if _discover_cache["result"] is not None and now - _discover_cache["at"] < DISCOVER_CACHE_SECONDS:
        cached = dict(_discover_cache["result"])
        cached["account"] = acct
        cached["freshness"] = "cached"
        return cached

    section = cfg.get("kaggle", {})
    rates = section.get("rate", {})
    custom_accels = section.get("accelerator", {})
    try:
        out = run(["kaggle", "kernels", "push", "--help"], timeout=30)
        tokens = parse_help_accelerators(out)
        error = None
        error_kind = None
    except BackendError as err:
        tokens = []
        error = str(err).splitlines()[0]
        error_kind = "unreachable"

    seen = {}
    for tok in tokens:
        name = normalize_accelerator_name(tok)
        seen[name] = {
            "name": name,
            "provider_id": tok,
            "vram_gb": None,
            "vram_free_gb": None,
            "vram_source": "unknown",
            "rate": rates.get(name),
            "eligible": "unknown",
            "evidence": f"kaggle kernels push --help mentions {tok}; VRAM unverified",
        }
    for alias, provider_id in custom_accels.items():
        low = alias.lower()
        seen[low] = {
            "name": low,
            "provider_id": provider_id,
            "vram_gb": None,
            "vram_free_gb": None,
            "vram_source": "unknown",
            "rate": rates.get(low),
            "eligible": "unknown",
            "evidence": f"configured in [kaggle].accelerator as {provider_id}; VRAM unverified",
        }

    result = {
        "backend": "kaggle",
        "account": acct,
        "source": "cli_help",
        "freshness": "live" if tokens else "unknown",
        "observed_at": now if tokens else None,
        "gpus": list(seen.values()),
        "error": error if not seen else None,
        "error_kind": error_kind if not seen else None,
    }
    _discover_cache.update(at=now, result=result)
    return result


def resolve_accelerator(cfg, gpu, provider_id=""):
    if provider_id:
        return provider_id
    custom = cfg.get("kaggle", {}).get("accelerator", {})
    if gpu in custom:
        return custom[gpu]
    for entry in discover(cfg).get("gpus", []):
        if entry["name"] == gpu.lower() or entry["provider_id"].lower() == gpu.lower():
            return entry["provider_id"]
    return gpu


def kernel_slug(cfg, job_id):
    return f"{username(cfg)}/gpupool-{job_id}"


def remote_ref(cfg, job_id):
    return kernel_slug(cfg, job_id)


def metadata(cfg, job_id):
    return {
        "id": kernel_slug(cfg, job_id),
        "title": f"gpupool-{job_id}",       # must match the slug after the /
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }


def submit(cfg, job_id, gpu, workdir, script, args, pip, hours, vram=0, provider_id=""):
    bundle = make_bundle(workdir)
    if len(bundle) > MAX_BUNDLE_BYTES:
        raise BackendError(f"work dir bundles to {len(bundle)} bytes; Kaggle limit here is "
                           f"{MAX_BUNDLE_BYTES}. Move data into a Kaggle dataset.")

    stage = job_dir(job_id) / "kaggle"
    stage.mkdir(exist_ok=True)
    source = runner_source("/kaggle/working/src", "/kaggle/working/outputs", script, args, pip,
                           bundle_b64=encode(bundle), remove_src=True, min_vram_gb=vram)
    (stage / "main.py").write_text(source)
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata(cfg, job_id), indent=2))

    accelerator = resolve_accelerator(cfg, gpu, provider_id)
    run(["kaggle", "kernels", "push", "-p", str(stage), "--accelerator", accelerator], timeout=600)
    return kernel_slug(cfg, job_id)


def parse_status(text):
    text = text.lower()
    if "complete" in text:
        return "done"
    if "error" in text:
        return "failed"
    if "cancel" in text:
        return "cancelled"
    return "running"       # queued or running


def status(cfg, job):
    try:
        out = run(["kaggle", "kernels", "status", job["remote_ref"]])
    except BackendError as err:
        if "Cannot access kernel" in str(err) or "404" in str(err):
            return "missing"
        raise
    return parse_status(out)


def fetch(cfg, job, dest):
    dest.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "kernels", "output", job["remote_ref"], "-p", str(dest), "-o"], timeout=1800)
    return dest


def logs(cfg, job, tail=100):
    if status(cfg, job) == "running":
        return "Kaggle shows logs only after the run ends. Watch it live at " \
               f"https://www.kaggle.com/code/{job['remote_ref']}"
    dest = job_dir(job["id"]) / "kaggle-output"
    fetch(cfg, job, dest)
    lines = []
    for log_file in dest.glob("*.log"):
        for line in log_file.read_text(errors="replace").splitlines():
            lines.append(line)
    return "\n".join(lines[-tail:])


def cancel(cfg, job):
    raise BackendError("Kaggle has no cancel command. Stop it here: "
                       f"https://www.kaggle.com/code/{job['remote_ref']}")
