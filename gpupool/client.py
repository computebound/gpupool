"""Talk to gpupoold over HTTP. Standard library only.

Server and token come from GPUPOOL_SERVER / GPUPOOL_TOKEN, else from the
[client] section of the config. No server configured = local mode.
"""

import io
import json
import os
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .backends.common import encode, make_bundle


class ClientError(RuntimeError):
    pass


def server_url(cfg):
    return os.environ.get("GPUPOOL_SERVER") or cfg["client"]["server"]


def token(cfg):
    return os.environ.get("GPUPOOL_TOKEN") or cfg["client"]["token"]


def call(cfg, method, path, body=None, raw=False):
    url = server_url(cfg).rstrip("/") + path
    headers = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if token(cfg):
        headers["Authorization"] = f"Bearer {token(cfg)}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = response.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")
        raise ClientError(f"{method} {path} -> {err.code}: {detail}") from None
    except urllib.error.URLError as err:
        raise ClientError(f"cannot reach gpupoold at {server_url(cfg)}: {err.reason}") from None
    return payload if raw else json.loads(payload)


def budget(cfg):
    return call(cfg, "GET", "/api/budget")


def plan(cfg, vram=0, hours=1.0, gpu="", backend="", allow_spend=False):
    return call(cfg, "POST", "/api/plan", {"vram": vram, "hours": hours, "gpu": gpu,
                                           "backend": backend, "allow_spend": allow_spend})


def submit(cfg, workdir, script, args=(), pip=(), vram=0, hours=1.0, gpu="", backend="",
           allow_spend=False, priority=0):
    workdir = Path(workdir).resolve()
    if not (workdir / script).exists():
        raise ClientError(f"{script} not found in {workdir}")
    body = {"script": script, "args": list(args), "pip": list(pip), "vram": vram, "hours": hours,
            "gpu": gpu, "backend": backend, "allow_spend": allow_spend, "priority": priority,
            "bundle_b64": encode(make_bundle(workdir))}
    return call(cfg, "POST", "/api/jobs", body)


def jobs(cfg, limit=20):
    return call(cfg, "GET", f"/api/jobs?limit={int(limit)}")


def job(cfg, job_id):
    return call(cfg, "GET", f"/api/jobs/{urllib.parse.quote(job_id)}")


def logs(cfg, job_id, tail=100):
    return call(cfg, "GET", f"/api/jobs/{urllib.parse.quote(job_id)}/logs?tail={int(tail)}")["logs"]


def fetch(cfg, job_id, dest):
    data = call(cfg, "GET", f"/api/jobs/{urllib.parse.quote(job_id)}/outputs", raw=True)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")
    return dest


def cancel(cfg, job_id):
    return call(cfg, "POST", f"/api/jobs/{urllib.parse.quote(job_id)}/cancel")


def adjust(cfg, backend, amount, note=""):
    return call(cfg, "POST", "/api/adjust", {"backend": backend, "amount": amount, "note": note})
