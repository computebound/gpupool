"""DGX Spark over ssh.

The work directory is copied to <remote_root>/<job_id>/ with rsync, then
run.sh starts under nohup. run.sh writes its exit code to exit_code when
it ends, so status is just "does exit_code exist yet".
"""

import shlex
import shutil

from .common import BackendError, job_dir, run


def remote_dir(cfg, job_id):
    return f"{cfg['spark']['remote_root']}/{job_id}"


def ssh(cfg, command, check=True):
    return run(["ssh", "-o", "BatchMode=yes", cfg["spark"]["host"], command], check=check)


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
    run(["rsync", "-az", f"{stage}/", f"{section['host']}:{remote}/"])
    # All three fds redirected and the background launch kept out of a
    # backgrounded subshell, so ssh returns at once instead of waiting
    # for the job. setsid gives the job its own process group for cancel.
    ssh(cfg, f"cd {remote} && {{ setsid nohup bash run.sh > run.log 2>&1 < /dev/null & echo $! > pid; }}")
    return remote


def status(cfg, job):
    remote = job["remote_ref"]
    out = ssh(cfg, f"if [ -f {remote}/exit_code ]; then cat {remote}/exit_code; "
                   f"elif kill -0 $(cat {remote}/pid) 2>/dev/null; then echo running; "
                   f"else echo lost; fi").strip()
    if out == "running":
        return "running"
    if out == "lost":
        return "failed"
    return "done" if out == "0" else "failed"


def logs(cfg, job, tail=100):
    return ssh(cfg, f"tail -n {int(tail)} {job['remote_ref']}/run.log", check=False)


def fetch(cfg, job, dest):
    dest.mkdir(parents=True, exist_ok=True)
    run(["rsync", "-az", f"{cfg['spark']['host']}:{job['remote_ref']}/outputs/", f"{dest}/"])
    return dest


def cancel(cfg, job):
    remote = job["remote_ref"]
    # kill the job's whole process group (run.sh, python, its children)
    out = ssh(cfg, f"kill -TERM -- -$(cat {remote}/pid) 2>/dev/null; echo 130 > {remote}/exit_code; echo ok",
              check=False)
    if "ok" not in out:
        raise BackendError(out)
