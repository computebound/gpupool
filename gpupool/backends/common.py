"""Helpers shared by the backends: running commands, job folders,
bundling the work directory, and background driver processes."""

import base64
import io
import json
import os
import shlex
import signal
import subprocess
import tarfile
import time
from pathlib import Path

from ..config import DATA_DIR


SKIP_NAMES = {".git", "__pycache__", ".venv", "venv", "outputs", ".ipynb_checkpoints"}

# The scheduler runs backend commands one after another, so one hung command
# (an ssh to a host that went away, a CLI waiting on the network) would stall
# every job. Every command gets a time limit. Background drivers, which hold
# a session open for the whole job, pass timeout=None.
DEFAULT_TIMEOUT = 300


# When the last backend command started. The watchdog uses it to tell a
# long but busy tick (many slow commands in a row) from a hung one.
ACTIVITY = {"at": 0.0}


class BackendError(RuntimeError):
    pass


def run(cmd, check=True, capture=True, cwd=None, timeout=DEFAULT_TIMEOUT):
    """Run a command list. Returns stdout as text. Raises BackendError on
    failure or when it runs longer than `timeout` seconds."""
    ACTIVITY["at"] = time.time()
    try:
        proc = subprocess.run(cmd, cwd=cwd, text=True, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE if capture else None,
                              stderr=subprocess.STDOUT if capture else None,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        raise BackendError(f"timed out after {timeout}s: {shlex.join(cmd)}") from None
    except FileNotFoundError:
        raise BackendError(f"command not found: {cmd[0]}") from None
    if check and proc.returncode != 0:
        raise BackendError(f"command failed ({proc.returncode}): {shlex.join(cmd)}\n{proc.stdout or ''}")
    return proc.stdout or ""


def job_dir(job_id):
    path = DATA_DIR / "jobs" / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_spec(job_id, spec):
    (job_dir(job_id) / "spec.json").write_text(json.dumps(spec, indent=2))


def load_spec(job_id):
    return json.loads((job_dir(job_id) / "spec.json").read_text())


def skip_member(tarinfo):
    parts = Path(tarinfo.name).parts
    if any(part in SKIP_NAMES for part in parts):
        return None
    return tarinfo


def make_bundle(workdir):
    """tar.gz of the work directory, without .git, venvs and old outputs."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for child in sorted(Path(workdir).iterdir()):
            tar.add(child, arcname=child.name, filter=skip_member)
    return buffer.getvalue()


DEVICE_PROBE_SNIPPET = r'''
def _gpupool_probe_devices():
    devices = []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        ).stdout
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[0]:
                continue
            name = parts[0]
            try:
                total_gb = round(float(parts[1]) / 1024, 2)
            except ValueError:
                total_gb = None
            try:
                free_gb = round(float(parts[2]) / 1024, 2)
            except ValueError:
                free_gb = None
            devices.append({"name": name, "total_gb": total_gb, "free_gb": free_gb})
    except Exception:
        pass
    if not devices:
        try:
            import torch
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    devices.append({
                        "name": torch.cuda.get_device_name(idx),
                        "total_gb": round(total_b / (1024 ** 3), 2),
                        "free_gb": round(free_b / (1024 ** 3), 2),
                    })
        except Exception:
            pass
    return devices
'''


def runner_source(src_dir, out_dir, script, args, pip, bundle_b64=None, bundle_path=None,
                  exit_with_code=True, remove_src=False, stream_output=False, min_vram_gb=0):
    """Python source that verifies GPU memory (when requested), unpacks the
    bundle, installs packages, and runs the script.

    The script sees GPUPOOL_OUTPUT_DIR; anything it writes there comes back
    with `gpupool fetch`.

    stream_output: copy the script's output line by line through print().
    Needed inside a Jupyter kernel (Colab), where a subprocess writes to the
    kernel's own stdout, which nobody reads: without it the logs are lost and
    the kernel looks silent to `colab exec`.
    """
    if bundle_b64 is not None:
        load_bundle = f"data = base64.b64decode({bundle_b64!r})"
    else:
        load_bundle = f"data = open({bundle_path!r}, 'rb').read()"

    finish = "sys.exit(result.returncode)" if exit_with_code else \
        "print('GPUPOOL_EXIT=' + str(result.returncode))"

    cleanup = "import shutil; shutil.rmtree(SRC, ignore_errors=True)\n" if remove_src else ""

    command = f"[sys.executable, {script!r}, *{list(args)!r}]"
    if stream_output:
        run_script = (
            f"proc = subprocess.Popen({command}, cwd=SRC, env=env, stdout=subprocess.PIPE,\n"
            "                        stderr=subprocess.STDOUT, text=True, errors='replace')\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "result = subprocess.CompletedProcess(proc.args, proc.wait())"
        )
    else:
        run_script = f"result = subprocess.run({command}, cwd=SRC, env=env)"

    insufficient_exit = "sys.exit(74)" if exit_with_code else "print('GPUPOOL_EXIT=74')"
    if min_vram_gb and min_vram_gb > 0:
        verify_block = (
            f"{DEVICE_PROBE_SNIPPET}\n"
            f"_MIN_VRAM_GB = {float(min_vram_gb)!r}\n"
            "_gpupool_ok = True\n"
            "_devices = _gpupool_probe_devices()\n"
            "if _devices:\n"
            "    _best = max(_devices, key=lambda d: (d['free_gb'] if d['free_gb'] is not None else (d['total_gb'] or 0)))\n"
            "    print('GPUPOOL_DEVICE=' + json.dumps(_best), flush=True)\n"
            "    _avail = _best['free_gb'] if _best['free_gb'] is not None else _best['total_gb']\n"
            "    if _avail is not None and _avail < _MIN_VRAM_GB:\n"
            "        print('GPUPOOL_INSUFFICIENT_VRAM=' + json.dumps({**_best, 'required_gb': _MIN_VRAM_GB}), flush=True)\n"
            "        _gpupool_ok = False\n"
            f"        {insufficient_exit}\n"
            "else:\n"
            "    print('GPUPOOL_INSUFFICIENT_VRAM=' + json.dumps({'name': 'none', 'total_gb': 0.0, 'free_gb': 0.0, 'required_gb': _MIN_VRAM_GB}), flush=True)\n"
            "    _gpupool_ok = False\n"
            f"    {insufficient_exit}\n"
        )
    else:
        verify_block = (
            f"{DEVICE_PROBE_SNIPPET}\n"
            "_gpupool_ok = True\n"
            "_devices = _gpupool_probe_devices()\n"
            "if _devices:\n"
            "    _best = max(_devices, key=lambda d: (d['free_gb'] if d['free_gb'] is not None else (d['total_gb'] or 0)))\n"
            "    print('GPUPOOL_DEVICE=' + json.dumps(_best), flush=True)\n"
        )

    body = (
        f"SRC = {src_dir!r}\n"
        f"OUT = {out_dir!r}\n"
        "os.makedirs(SRC, exist_ok=True)\n"
        "os.makedirs(OUT, exist_ok=True)\n"
        f"{load_bundle}\n"
        "_tar = tarfile.open(fileobj=io.BytesIO(data))\n"
        "_tar.extractall(SRC, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))\n"
        "_tar.close()\n"
        f"PIP = {list(pip)!r}\n"
        "if PIP:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PIP], check=True)\n"
        "env = dict(os.environ, GPUPOOL_OUTPUT_DIR=OUT, PYTHONUNBUFFERED='1')\n"
        f"{run_script}\n"
        f"{cleanup}{finish}\n"
    )
    indented_body = "\n".join("    " + line if line else "" for line in body.splitlines())

    return f'''# generated by gpupool
import base64, io, json, os, subprocess, sys, tarfile

{verify_block}
result = subprocess.CompletedProcess([], 74)
if _gpupool_ok:
{indented_body}
'''


def parse_device_probe(output):
    """Parse GPUPOOL_DEVICE and GPUPOOL_INSUFFICIENT_VRAM JSON lines from runner output."""
    device = None
    insufficient = None
    for line in str(output or "").splitlines():
        if line.startswith("GPUPOOL_DEVICE="):
            try:
                device = json.loads(line.split("=", 1)[1])
            except ValueError:
                pass
        elif line.startswith("GPUPOOL_INSUFFICIENT_VRAM="):
            try:
                insufficient = json.loads(line.split("=", 1)[1])
            except ValueError:
                pass
    return device, insufficient


def encode(data):
    return base64.b64encode(data).decode("ascii")


# --- background drivers -------------------------------------------------
# Modal and Colab jobs need a local process that stays alive while the job
# runs. We start it detached, log to driver.log, and write its exit code
# to driver.exit when it ends.

def spawn_driver(job_id, argv):
    folder = job_dir(job_id)
    exit_file = folder / "driver.exit"
    outcome_file = folder / "driver.outcome"
    log_file = folder / "driver.log"
    # Clear stale completion files from an earlier attempt (e.g. after requeue).
    exit_file.unlink(missing_ok=True)
    outcome_file.unlink(missing_ok=True)
    shell = f"{shlex.join(argv)}; echo $? > {shlex.quote(str(exit_file))}"
    with open(log_file, "ab") as log:
        # own session: the driver outlives a daemon restart
        proc = subprocess.Popen(["sh", "-c", shell], stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    (folder / "driver.pid").write_text(f"{proc.pid} {boot_id() or ''}".strip())
    return proc.pid


_boot = {}


def boot_id():
    """Changes on every reboot, and only then. A pid from before a reboot
    means nothing. None if it cannot be read (then pids are trusted)."""
    if "id" in _boot:
        return _boot["id"]
    linux = Path("/proc/sys/kernel/random/boot_id")
    if linux.exists():
        _boot["id"] = linux.read_text().strip()
        return _boot["id"]
    try:
        # kern.bootsessionuuid, unlike kern.boottime, does not move when the clock is set
        out = subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    if not out:
        return None
    _boot["id"] = out
    return out


def driver_pid(job_id):
    """The driver's pid, or None if there is none or it is from before a reboot."""
    pid_file = job_dir(job_id) / "driver.pid"
    if not pid_file.exists():
        return None
    parts = pid_file.read_text().split()
    if not parts or not parts[0].isdigit():
        return None
    current = boot_id()
    if len(parts) > 1 and current is not None and parts[1] != current:
        return None
    return int(parts[0])


def save_outcome(job_id, outcome):
    """Write structured driver outcome atomically so status/scheduler can tell
    a confirmed pre-execution refusal apart from a user script exit code."""
    folder = job_dir(job_id)
    tmp = folder / "driver.outcome.tmp"
    tmp.write_text(json.dumps(outcome, indent=2))
    tmp.replace(folder / "driver.outcome")


def load_outcome(job_id):
    """Read structured driver outcome if present, else None."""
    path = job_dir(job_id) / "driver.outcome"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def driver_status(job_id):
    """running | done | failed | refused | insufficient_vram | lost | missing (never started)"""
    folder = job_dir(job_id)
    exit_file = folder / "driver.exit"
    if exit_file.exists():
        outcome = load_outcome(job_id)
        if outcome and outcome.get("kind") in ("done", "failed", "refused", "insufficient_vram"):
            return outcome["kind"]
        code = exit_file.read_text().strip()
        return "done" if code == "0" else "failed"
    if not (folder / "driver.pid").exists():
        return "missing"
    pid = driver_pid(job_id)
    if pid and pid_alive(pid):
        return "running"
    return "lost"


def driver_ended_at(job_id):
    """When the driver wrote its exit code, or None."""
    exit_file = job_dir(job_id) / "driver.exit"
    return exit_file.stat().st_mtime if exit_file.exists() else None


def driver_log(job_id, tail=100):
    log_file = job_dir(job_id) / "driver.log"
    if not log_file.exists():
        return ""
    lines = log_file.read_text(errors="replace").splitlines()
    return "\n".join(lines[-tail:])


def kill_driver(job_id):
    pid = driver_pid(job_id)
    if pid and pid_alive(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
