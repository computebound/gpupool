"""DGX Spark over ssh.

The work directory is copied to <remote_root>/<job_id>/ with rsync, then
run.sh starts under nohup. run.sh writes its exit code to exit_code when
it ends, so status is just "does exit_code exist yet".
"""

import shlex
import shutil
import time

from .common import BackendError, job_dir, run

# No password prompts (launchd has no terminal), give up fast on a host
# that is down, and notice a connection that died mid-command.
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
RSYNC_TIMEOUT = 1800          # big work dirs take a while


def remote_dir(cfg, job_id):
    return f"{cfg['spark']['remote_root']}/{job_id}"


def remote_ref(cfg, job_id):
    return remote_dir(cfg, job_id)


def ssh(cfg, command, check=True, timeout=120):
    return run(["ssh", *SSH_OPTIONS, cfg["spark"]["host"], command], check=check, timeout=timeout)


def rsync(src, dest):
    run(["rsync", "-az", "-e", shlex.join(["ssh", *SSH_OPTIONS]), src, dest], timeout=RSYNC_TIMEOUT)


# The Spark's GPU shares its 128 GB with the CPU, and other work (vLLM
# servers, notebooks) runs there too. Before sending a job we ask how much
# memory is actually free. Cached briefly so planning stays fast.
_memory_cache = {"at": 0.0, "value": None, "error": None}
MEMORY_CACHE_SECONDS = 30


def available_gb(cfg):
    """Free memory on the Spark in GB, as `free` reports it. Raises BackendError
    if the Spark cannot be reached."""
    now = time.time()
    if now - _memory_cache["at"] < MEMORY_CACHE_SECONDS:
        if _memory_cache["error"]:
            raise BackendError(_memory_cache["error"])
        return _memory_cache["value"]
    try:
        out = ssh(cfg, "free -m | awk '/^Mem:/ {print $7}'", timeout=30).strip()
        value = int(out.splitlines()[-1]) / 1024
        _memory_cache.update(at=now, value=value, error=None)
        return value
    except (BackendError, ValueError, IndexError) as err:
        message = f"unreachable: {str(err).splitlines()[0]}"
        _memory_cache.update(at=now, value=None, error=message)
        raise BackendError(message) from None


def forget_memory():
    """After sending a job, ask again next time instead of using the cache."""
    _memory_cache["at"] = 0.0


def run_script(python, script, args, pip):
    lines = [
        "#!/bin/bash",
        'cd "$(dirname "$0")"',
        'export GPUPOOL_OUTPUT_DIR="$PWD/outputs"',
        "mkdir -p outputs",
    ]
    if pip:
        lines.append(f"{python} -m pip install -q {shlex.join(pip)} || {{ echo 99 > exit_code; exit 99; }}")
    lines.append(f"{python} {shlex.join([script, *args])}")
    lines.append("echo $? > exit_code")
    return "\n".join(lines) + "\n"


def submit(cfg, job_id, gpu, workdir, script, args, pip, hours):
    section = cfg["spark"]
    stage = job_dir(job_id) / "spark"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(workdir, stage, ignore=shutil.ignore_patterns(".git", ".venv", "venv", "outputs"))
    (stage / "run.sh").write_text(run_script(section["python"], script, args, pip))

    remote = remote_dir(cfg, job_id)
    ssh(cfg, f"mkdir -p {remote}")
    rsync(f"{stage}/", f"{section['host']}:{remote}/")
    # All three fds redirected and the background launch kept out of a
    # backgrounded subshell, so ssh returns at once instead of waiting
    # for the job. setsid gives the job its own process group for cancel.
    ssh(cfg, f"cd {remote} && {{ setsid nohup bash run.sh > run.log 2>&1 < /dev/null & echo $! > pid; }}")
    return remote


def status(cfg, job):
    remote = job["remote_ref"]
    lines = ssh(cfg, f"if [ -f {remote}/exit_code ]; then cat {remote}/exit_code; "
                     f"elif [ ! -s {remote}/pid ]; then echo missing; "
                     f"elif kill -0 $(cat {remote}/pid) 2>/dev/null; then echo running; "
                     f"else echo lost; fi").strip().splitlines()
    out = lines[-1].strip() if lines else ""
    if out in ("running", "missing"):
        return out
    if out == "lost":
        return "failed"
    return "done" if out == "0" else "failed"


def ended_at(cfg, job):
    """When run.sh wrote exit_code, by the Spark's clock."""
    out = ssh(cfg, f"stat -c %Y {job['remote_ref']}/exit_code", timeout=30).strip()
    return float(out.splitlines()[-1])


def logs(cfg, job, tail=100):
    return ssh(cfg, f"tail -n {int(tail)} {job['remote_ref']}/run.log", check=False)


def fetch(cfg, job, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rsync(f"{cfg['spark']['host']}:{job['remote_ref']}/outputs/", f"{dest}/")
    return dest


def cancel(cfg, job):
    remote = job["remote_ref"]
    # kill the job's whole process group (run.sh, python, its children)
    out = ssh(cfg, f"kill -TERM -- -$(cat {remote}/pid) 2>/dev/null; echo 130 > {remote}/exit_code; echo ok",
              check=False)
    if "ok" not in out:
        raise BackendError(out)
