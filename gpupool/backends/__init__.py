"""Each backend module implements a uniform provider interface:

    remote_ref(cfg, job_id) -> str      the name the job will have on the backend
    discover(cfg) -> dict               read-only hardware/capability discovery
    balance(cfg, force=False) -> dict   read-only balance/quota/usage reading
    submit(cfg, job_id, gpu, workdir, script, args, pip, hours, vram=0, provider_id="") -> remote_ref
    status(cfg, job) -> "running" | "done" | "failed" | "cancelled" | "refused" | "insufficient_vram"
    logs(cfg, job, tail) -> str
    fetch(cfg, job, dest) -> Path
    cancel(cfg, job)

Federated remote gpupoold instances are addressed as `peer:<name>` and resolved
dynamically through `get_backend()`.
"""

from . import colab, kaggle, modal_backend, peer, spark
from .common import BackendError

BACKENDS = {
    "spark": spark,
    "kaggle": kaggle,
    "colab": colab,
    "modal": modal_backend,
}

_peer_cache = {}


def is_peer(name):
    return isinstance(name, str) and name.startswith("peer:") and len(name) > 5


def get_backend(name):
    """Return the backend module/adapter for a local backend or `peer:<name>`."""
    if name in BACKENDS:
        return BACKENDS[name]
    if is_peer(name):
        peer_name = name[5:]
        if peer_name not in _peer_cache:
            _peer_cache[peer_name] = peer.PeerBackend(peer_name)
        return _peer_cache[peer_name]
    return None


def known_backends(cfg):
    """All local backends plus configured `peer:<name>` entries."""
    names = list(BACKENDS.keys())
    for peer_name in cfg.get("peers", {}):
        full = f"peer:{peer_name}"
        if full not in names:
            names.append(full)
    return names


__all__ = ["BACKENDS", "BackendError", "get_backend", "is_peer", "known_backends", "peer"]
