"""Each backend module implements a uniform provider interface:

    remote_ref(cfg, job_id) -> str      the name the job will have on the backend
    discover(cfg) -> dict               read-only hardware/capability discovery
    balance(cfg, force=False) -> dict   read-only balance/quota/usage reading
    submit(cfg, job_id, gpu, workdir, script, args, pip, hours, vram=0, provider_id="") -> remote_ref
    status(cfg, job) -> "running" | "done" | "failed" | "cancelled" | "refused" | "insufficient_vram"
    logs(cfg, job, tail) -> str
    fetch(cfg, job, dest) -> Path
    cancel(cfg, job)
"""

from . import colab, kaggle, modal_backend, spark
from .common import BackendError

BACKENDS = {
    "spark": spark,
    "kaggle": kaggle,
    "colab": colab,
    "modal": modal_backend,
}

__all__ = ["BACKENDS", "BackendError"]
