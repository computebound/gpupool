"""Kaggle kernels.

Kaggle runs one file per kernel, so we inline the whole work directory
into that file as a base64 tarball (limit ~900 KB; put big data in a
Kaggle dataset instead). Pushing the kernel starts the run. Outputs
written to GPUPOOL_OUTPUT_DIR land in /kaggle/working/outputs.

Kaggle has no cancel command: stop a run from the kernel's web page.
Logs are only available after the run ends.
"""

import json
import os
from pathlib import Path

from .common import BackendError, encode, job_dir, make_bundle, run, runner_source


MAX_BUNDLE_BYTES = 900_000


def username(cfg):
    name = cfg["kaggle"].get("username") or os.environ.get("KAGGLE_USERNAME", "")
    if name:
        return name
    creds = Path("~/.kaggle/kaggle.json").expanduser()
    if creds.exists():
        return json.loads(creds.read_text())["username"]
    raise BackendError("Kaggle username unknown: set kaggle.username in config or create ~/.kaggle/kaggle.json")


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


def submit(cfg, job_id, gpu, workdir, script, args, pip, hours):
    bundle = make_bundle(workdir)
    if len(bundle) > MAX_BUNDLE_BYTES:
        raise BackendError(f"work dir bundles to {len(bundle)} bytes; Kaggle limit here is "
                           f"{MAX_BUNDLE_BYTES}. Move data into a Kaggle dataset.")

    stage = job_dir(job_id) / "kaggle"
    stage.mkdir(exist_ok=True)
    source = runner_source("/kaggle/working/src", "/kaggle/working/outputs", script, args, pip,
                           bundle_b64=encode(bundle), remove_src=True)
    (stage / "main.py").write_text(source)
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata(cfg, job_id), indent=2))

    accelerator = cfg["kaggle"]["accelerator"][gpu]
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
