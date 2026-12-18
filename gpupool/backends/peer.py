"""Federated peer backend: treat another gpupoold instance as a backend.

Configured under `[peers.<name>]` and referenced in `order` as `"peer:<name>"`.
Every request carries `X-Gpupool-Hops: 1` so the peer executes only on its own
local backends (1-hop max, preventing A -> B -> A forwarding loops). Credentials
stay on each owner's daemon; peers communicate strictly over the authenticated
HTTP API.
"""

import getpass
import io
import json
import socket
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .common import ACTIVITY, BackendError, encode, make_bundle

DISCOVER_CACHE_SECONDS = 30
_discover_cache = {}
_balance_cache = {}
_last_error = {}


def clear_cache():
    _discover_cache.clear()
    _balance_cache.clear()
    _last_error.clear()


def peer_config(cfg, peer_name):
    section = cfg.get("peers", {}).get(peer_name)
    if not section or not section.get("url"):
        raise BackendError(f"peer:{peer_name} has no url configured under [peers.{peer_name}]")
    return section


def peer_headers(section, hops=1):
    headers = {
        "X-Gpupool-Client": f"{getpass.getuser()}@{socket.gethostname()} gpupoold peer",
        "X-Gpupool-Hops": str(hops),
    }
    token = section.get("token", "")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def http_call(url, method="GET", headers=None, body=None, raw=False, timeout=60):
    """Perform an HTTP call to a peer gpupoold. Raises BackendError on failure."""
    ACTIVITY["at"] = time.time()
    req_headers = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace").strip()
        raise BackendError(f"peer {method} {url} -> HTTP {err.code}: {detail}") from None
    except urllib.error.URLError as err:
        raise BackendError(f"cannot reach peer at {url}: {err.reason}") from None
    except TimeoutError:
        raise BackendError(f"timed out after {timeout}s: {method} {url}") from None
    return payload if raw else json.loads(payload)


def _call_peer(cfg, peer_name, method, path, body=None, raw=False, timeout=60, hops=1):
    section = peer_config(cfg, peer_name)
    url = section["url"].rstrip("/") + path
    return http_call(url, method=method, headers=peer_headers(section, hops=hops),
                     body=body, raw=raw, timeout=timeout)


class PeerBackend:
    """Thin backend adapter bound to one `[peers.<name>]` entry."""

    def __init__(self, peer_name):
        self.peer_name = peer_name
        self.backend_name = f"peer:{peer_name}"

    def account_id(self, cfg):
        section = cfg.get("peers", {}).get(self.peer_name, {})
        return section.get("url") or self.backend_name

    def health(self, cfg):
        section = peer_config(cfg, self.peer_name)
        url = section["url"].rstrip("/") + "/healthz"
        return http_call(url, method="GET", timeout=15)

    def discover(self, cfg):
        now = time.time()
        key = (self.peer_name, self.account_id(cfg))
        cached = _discover_cache.get(key)
        if cached and now - cached["at"] < DISCOVER_CACHE_SECONDS:
            res = dict(cached["result"])
            res["freshness"] = "cached"
            return res

        try:
            data = _call_peer(cfg, self.peer_name, "GET", "/api/capabilities", timeout=20)
        except BackendError as err:
            msg = str(err).splitlines()[0]
            kind = "account_restriction" if "HTTP 401" in msg or "HTTP 403" in msg else "unreachable"
            return {
                "backend": self.backend_name, "account": self.account_id(cfg),
                "source": f"{self.backend_name} /api/capabilities",
                "freshness": "live", "observed_at": now, "gpus": [],
                "error": msg, "error_kind": kind,
            }

        gpus = []
        for entry in data.get("gpus", []):
            item = dict(entry)
            item["rate"] = entry.get("rate")
            item["evidence"] = entry.get("evidence") or f"{self.backend_name}: {entry.get('name')}"
            gpus.append(item)

        res = {
            "backend": self.backend_name,
            "account": self.account_id(cfg),
            "source": f"{self.backend_name} /api/capabilities",
            "freshness": "live",
            "observed_at": now,
            "gpus": gpus,
            "error": None if gpus else "peer exposes no shareable GPUs",
            "error_kind": None if gpus else "unsupported_hardware",
        }
        _discover_cache[key] = {"at": now, "result": res}
        return res

    def balance(self, cfg, force=False, now=None):
        now = now or time.time()
        ttl = cfg.get("server", {}).get("balance_ttl_seconds", 120)
        key = (self.peer_name, self.account_id(cfg))
        cached = _balance_cache.get(key)
        if not force and cached and now - cached["at"] <= ttl:
            res = dict(cached["result"])
            res["freshness"] = "cached"
            return res

        try:
            caps = _call_peer(cfg, self.peer_name, "GET", "/api/capabilities", timeout=20)
        except BackendError as err:
            msg = str(err).splitlines()[0]
            return {
                "backend": self.backend_name, "account": self.account_id(cfg),
                "source": f"{self.backend_name} /api/capabilities",
                "unit": "hours", "status": "unknown",
                "supports": {"balance": True, "usage": True, "reset": False, "expiration": False},
                "remaining": None, "used": None, "total": None, "billed_cost": None,
                "resets_at": None, "expires_at": None, "observed_at": now,
                "freshness": "unknown", "error": msg,
            }

        # If the peer assigns us a weekly guest GPU-hour quota, surface it directly.
        quota_total = caps.get("quota_hours_week")
        quota_left = caps.get("quota_hours_left")
        if quota_total is not None and quota_left is not None:
            rem = max(float(quota_left), 0.0)
            used = max(float(quota_total) - rem, 0.0)
            res = {
                "backend": self.backend_name, "account": self.account_id(cfg),
                "source": f"{self.backend_name} guest quota",
                "unit": "hours", "status": "zero" if rem <= 0 else "known",
                "supports": {"balance": True, "usage": True, "reset": False, "expiration": False},
                "remaining": round(rem, 4), "used": round(used, 4), "total": round(float(quota_total), 4),
                "billed_cost": None, "resets_at": None, "expires_at": None,
                "observed_at": now, "freshness": "live", "error": None,
            }
            _balance_cache[key] = {"at": now, "result": res}
            return res

        # Otherwise check if all exposed peer backends are unmetered self-hosted hardware.
        devices = [
            {"name": g["name"], "provider_id": g.get("provider_id", g["name"]),
             "total_gb": g.get("vram_gb"), "free_gb": g.get("vram_free_gb")}
            for g in caps.get("gpus", [])
        ]
        if caps.get("unmetered_only"):
            res = {
                "backend": self.backend_name, "account": self.account_id(cfg),
                "source": f"{self.backend_name} /api/capabilities",
                "unit": "GB", "status": "not_applicable", "monetary_balance": "not_applicable",
                "supports": {"balance": False, "usage": False, "reset": False, "expiration": False, "memory": True},
                "remaining": None, "used": None, "total": None, "billed_cost": None,
                "resets_at": None, "expires_at": None, "observed_at": now,
                "freshness": "live", "devices": devices, "error": None,
            }
            _balance_cache[key] = {"at": now, "result": res}
            return res

        # Peer exposes metered backends without a separate guest quota: report its
        # aggregate availability read-only from /api/budget.
        try:
            rows = _call_peer(cfg, self.peer_name, "GET", "/api/budget", timeout=20)
        except BackendError as err:
            msg = str(err).splitlines()[0]
            return {
                "backend": self.backend_name, "account": self.account_id(cfg),
                "source": f"{self.backend_name} /api/budget",
                "unit": "units", "status": "unknown", "supports": {"balance": True},
                "remaining": None, "used": None, "total": None, "billed_cost": None,
                "resets_at": None, "expires_at": None, "observed_at": now,
                "freshness": "unknown", "error": msg,
            }

        has_available = any(
            r.get("status") == "not_applicable" or (r.get("left") is not None and r["left"] > 0)
            for r in rows
        )
        res = {
            "backend": self.backend_name, "account": self.account_id(cfg),
            "source": f"{self.backend_name} /api/budget",
            "unit": "peer",
            "status": "not_applicable" if has_available else "zero",
            "monetary_balance": "peer_managed",
            "supports": {"balance": False, "usage": False, "reset": False, "expiration": False},
            "remaining": None if has_available else 0.0,
            "used": None, "total": None, "billed_cost": None,
            "resets_at": None, "expires_at": None, "observed_at": now,
            "freshness": "live", "devices": devices, "error": None,
        }
        _balance_cache[key] = {"at": now, "result": res}
        return res

    def remote_ref(self, cfg, job_id):
        # Deterministic lookup key in case submit times out before returning the peer's job id.
        return f"ext:{job_id}"

    def submit(self, cfg, job_id, gpu, workdir, script, args, pip, hours, vram=0, provider_id=""):
        body = {
            "script": script,
            "args": list(args),
            "pip": list(pip),
            "vram": vram,
            "hours": hours,
            "gpu": gpu or "",
            "backend": "",
            "allow_spend": False,
            "priority": 0,
            "bundle_b64": encode(make_bundle(workdir)),
            "external_id": job_id,
        }
        row = _call_peer(cfg, self.peer_name, "POST", "/api/jobs", body=body, timeout=300)
        return row["id"]

    def _fetch_job(self, cfg, job):
        ref = job["remote_ref"] or f"ext:{job['id']}"
        if ref.startswith("ext:"):
            ext_id = urllib.parse.quote(ref[4:])
            return _call_peer(cfg, self.peer_name, "GET", f"/api/jobs/by-external/{ext_id}", timeout=30)
        return _call_peer(cfg, self.peer_name, "GET", f"/api/jobs/{urllib.parse.quote(ref)}", timeout=30)

    def status(self, cfg, job):
        try:
            row = self._fetch_job(cfg, job)
        except BackendError as err:
            if "HTTP 404" in str(err):
                return "missing"
            raise
        state = row.get("status", "running")
        if row.get("error"):
            _last_error[job["id"]] = row["error"]
        if state in ("queued", "dispatching", "running"):
            return "running"
        if state in ("done", "failed", "cancelled"):
            return state
        return "running"

    def outcome_detail(self, cfg, job):
        err = _last_error.get(job["id"])
        if err:
            return {"kind": "failed", "phase": "peer", "gpu": job["gpu"],
                    "reason": f"{self.backend_name}: {err}"}
        return None

    def logs(self, cfg, job, tail=100):
        row = self._fetch_job(cfg, job)
        pid = urllib.parse.quote(row["id"])
        data = _call_peer(cfg, self.peer_name, "GET", f"/api/jobs/{pid}/logs?tail={int(tail)}", timeout=30)
        return data.get("logs", "")

    def fetch(self, cfg, job, dest):
        row = self._fetch_job(cfg, job)
        pid = urllib.parse.quote(row["id"])
        raw = _call_peer(cfg, self.peer_name, "GET", f"/api/jobs/{pid}/outputs", raw=True, timeout=600)
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            tar.extractall(dest, filter="data")
        return dest

    def cancel(self, cfg, job):
        row = self._fetch_job(cfg, job)
        pid = urllib.parse.quote(row["id"])
        _call_peer(cfg, self.peer_name, "POST", f"/api/jobs/{pid}/cancel", timeout=30)
