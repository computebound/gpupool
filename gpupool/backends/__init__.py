"""Each backend module has the same six functions:

    remote_ref(cfg, job_id) -> str      the name the job will have on the backend
    submit(cfg, job_id, gpu, workdir, script, args, pip, hours) -> remote_ref
    status(cfg, job) -> "running" | "done" | "failed" | "cancelled"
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
