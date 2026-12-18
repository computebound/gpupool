"""SSH GPU host backend (works with discrete NVIDIA GPUs and unified-memory
systems such as DGX Spark).

GPU identity and total/free memory are discovered live over SSH via
`nvidia-smi` (falling back to `free -m` on unified-memory GPUs like GB10).
The work directory is copied to <remote_root>/<job_id>/ with rsync, then
run.sh starts under setsid/nohup. run.sh writes its exit code to exit_code
when it ends, so status is just "does exit_code exist yet".
"""

import re
import shlex
import shutil
import time

from .common import BackendError, job_dir, run

# No password prompts (launchd/systemd has no terminal), give up fast on a
# host that is down, and notice a connection that died mid-command.
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
RSYNC_TIMEOUT = 1800          # big work dirs take a while


def shell_path(path):
    """Safely quote a remote path for POSIX sh while preserving leading ~/."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def account_id(cfg):
    return cfg["spark"].get("host") or "spark"


def normalize_gpu_name(raw):
    """Normalize an nvidia-smi GPU name to a short lowercase token (e.g. 'gb10', 'rtx4090')."""
    text = str(raw or "").strip().lower()
    for prefix in ("nvidia geforce ", "nvidia tesla ", "nvidia "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text or "gpu"


def remote_dir(cfg, job_id):
    return f"{cfg['spark']['remote_root']}/{job_id}"


def remote_ref(cfg, job_id):
    return remote_dir(cfg, job_id)


def ssh(cfg, command, check=True, timeout=120):
    return run(["ssh", *SSH_OPTIONS, cfg["spark"]["host"], command], check=check, timeout=timeout)


def rsync(src, dest):
    run(["rsync", "-az", "-e", shlex.join(["ssh", *SSH_OPTIONS]), src, dest], timeout=RSYNC_TIMEOUT)


# Cached live host probe so planning stays fast.
_memory_cache = {"at": 0.0, "value": None, "error": None}
_discover_cache = {"at": 0.0, "host": None, "result": None}
MEMORY_CACHE_SECONDS = 30


def parse_nvidia_free_gb(text):
    """Max free GPU VRAM in GB from `nvidia-smi --query-gpu=memory.free`, or None."""
    values = []
    for line in text.splitlines():
        token = line.strip()
        if not token or token == "[N/A]":
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return max(values) / 1024 if values else None


def parse_system_free_gb(text):
    """Available system RAM in GB from `free -m`, or None."""
    for line in reversed(text.splitlines()):
        token = line.strip()
        if not token:
            continue
        try:
            return float(token) / 1024
        except ValueError:
            continue
    return None


def parse_system_mem_pair_gb(text):
    """Return (total_gb, avail_gb) from `free -m | awk '/^Mem:/ {print $2, $7}'`."""
    for line in reversed(text.splitlines()):
        parts = line.split()
        if len(parts) >= 2:
            try:
                return float(parts[0]) / 1024, float(parts[1]) / 1024
            except ValueError:
                continue
        elif len(parts) == 1:
            try:
                val = float(parts[0]) / 1024
                return None, val
            except ValueError:
                continue
    return None, None


def probe_memory_gb(cfg):
    """Query free memory in GB according to spark.memory_mode:
      auto    - use nvidia-smi free VRAM when numeric (discrete GPUs), else
                fall back to system available RAM (unified-memory GPUs like GB10)
      vram    - require nvidia-smi free VRAM
      unified - use system available RAM (`free -m`)
    """
    mode = cfg["spark"].get("memory_mode", "auto")
    if mode == "unified":
        out = ssh(cfg, "free -m | awk '/^Mem:/ {print $7}'", timeout=30)
        value = parse_system_free_gb(out)
        if value is None:
            raise ValueError(f"unexpected free output: {out!r}")
        return value
    if mode == "vram":
        out = ssh(cfg, "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", timeout=30)
        value = parse_nvidia_free_gb(out)
        if value is None:
            raise ValueError(f"nvidia-smi did not report numeric free VRAM: {out!r}")
        return value
    # auto: one SSH round-trip covers both discrete and unified-memory hosts
    out = ssh(
        cfg,
        "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null; "
        "echo __GPUPOOL_MEM__; free -m | awk '/^Mem:/ {print $7}'",
        timeout=30,
    )
    gpu_part, _, sys_part = out.partition("__GPUPOOL_MEM__")
    value = parse_nvidia_free_gb(gpu_part)
    if value is not None:
        return value
    value = parse_system_free_gb(sys_part)
    if value is None:
        raise ValueError(f"could not parse free memory from host output: {out!r}")
    return value


def available_gb(cfg):
    """Free memory on the SSH host in GB. Raises BackendError if unreachable."""
    now = time.time()
    if now - _memory_cache["at"] < MEMORY_CACHE_SECONDS:
        if _memory_cache["error"]:
            raise BackendError(_memory_cache["error"])
        return _memory_cache["value"]
    try:
        value = probe_memory_gb(cfg)
        _memory_cache.update(at=now, value=value, error=None)
        return value
    except (BackendError, ValueError, IndexError) as err:
        message = f"unreachable: {str(err).splitlines()[0]}"
        _memory_cache.update(at=now, value=None, error=message)
        raise BackendError(message) from None


def forget_memory():
    """After sending a job, ask again next time instead of using the cache."""
    _memory_cache["at"] = 0.0
    _discover_cache["at"] = 0.0


def discover(cfg):
    """Read-only SSH discovery of GPU identity and live total/free memory."""
    host = account_id(cfg)
    now = time.time()
    if _discover_cache["host"] == host and now - _discover_cache["at"] < MEMORY_CACHE_SECONDS:
        cached = dict(_discover_cache["result"])
        cached["freshness"] = "cached"
        return cached

    mode = cfg["spark"].get("memory_mode", "auto")
    try:
        out = ssh(
            cfg,
            "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null; "
            "echo __GPUPOOL_MEM__; free -m | awk '/^Mem:/ {print $2, $7}'",
            timeout=30,
        )
    except BackendError as err:
        msg = f"unreachable: {str(err).splitlines()[0]}"
        result = {"backend": "spark", "account": host, "source": "ssh_probe",
                  "freshness": "live", "observed_at": now, "gpus": [],
                  "error": msg, "error_kind": "unreachable"}
        _discover_cache.update(at=now, host=host, result=result)
        return result

    gpu_part, _, sys_part = out.partition("__GPUPOOL_MEM__")
    sys_total, sys_free = parse_system_mem_pair_gb(sys_part)
    gpus = []
    for line in gpu_part.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0]:
            continue
        raw_name = parts[0]
        short = normalize_gpu_name(raw_name)
        try:
            nv_total = float(parts[1]) / 1024 if len(parts) > 1 else None
        except ValueError:
            nv_total = None
        try:
            nv_free = float(parts[2]) / 1024 if len(parts) > 2 else None
        except ValueError:
            nv_free = None

        if mode == "unified":
            total_gb, free_gb, mem_src = sys_total, sys_free, "live_unified"
        elif mode == "vram":
            total_gb, free_gb, mem_src = nv_total, nv_free, "live_vram"
        elif nv_free is not None:
            total_gb, free_gb, mem_src = nv_total, nv_free, "live_vram"
        else:
            total_gb, free_gb, mem_src = sys_total, sys_free, "live_unified"

        gpus.append({
            "name": short,
            "provider_id": raw_name,
            "vram_gb": round(total_gb, 2) if total_gb is not None else None,
            "vram_free_gb": round(free_gb, 2) if free_gb is not None else None,
            "vram_source": "live" if free_gb is not None else "unknown",
            "rate": 0.0,
            "eligible": "yes",
            "evidence": f"ssh live probe ({mem_src}): {raw_name}",
        })

    # Optional user-configured overrides (e.g. aliases) if host reported no nvidia-smi lines
    if not gpus and cfg["spark"].get("gpus"):
        for name, mem in cfg["spark"]["gpus"].items():
            gpus.append({
                "name": name.lower(),
                "provider_id": name,
                "vram_gb": float(mem) if mem is not None else None,
                "vram_free_gb": round(sys_free, 2) if sys_free is not None else None,
                "vram_source": "config",
                "rate": 0.0,
                "eligible": "yes",
                "evidence": "configured in [spark].gpus",
            })

    if gpus:
        best_free = max((g["vram_free_gb"] for g in gpus if g["vram_free_gb"] is not None), default=None)
        if best_free is not None:
            _memory_cache.update(at=now, value=best_free, error=None)

    result = {"backend": "spark", "account": host, "source": "ssh_probe",
              "freshness": "live", "observed_at": now, "gpus": gpus,
              "error": None if gpus else "no NVIDIA GPU reported by host",
              "error_kind": None if gpus else "unsupported_hardware"}
    _discover_cache.update(at=now, host=host, result=result)
    return result


def balance(cfg, force=False):
    """Read-only availability reading for a self-hosted SSH GPU machine.

    Monetary balance is not applicable for unmetered local/SSH hardware;
    live device availability and free memory come from the host probe.
    """
    if force:
        forget_memory()
    info = discover(cfg)
    now = info.get("observed_at") or time.time()
    if info.get("error"):
        return {
            "backend": "spark",
            "account": info.get("account", account_id(cfg)),
            "source": "ssh_probe",
            "unit": "GB",
            "status": "unknown",
            "monetary_balance": "not_applicable",
            "supports": {"balance": False, "usage": False, "reset": False, "expiration": False, "memory": True},
            "remaining": None,
            "used": None,
            "total": None,
            "billed_cost": None,
            "resets_at": None,
            "expires_at": None,
            "observed_at": now,
            "freshness": info.get("freshness", "unknown"),
            "devices": [],
            "error": info["error"],
        }
    devices = [
        {"name": g["name"], "provider_id": g["provider_id"],
         "total_gb": g.get("vram_gb"), "free_gb": g.get("vram_free_gb")}
        for g in info.get("gpus", [])
    ]
    return {
        "backend": "spark",
        "account": info.get("account", account_id(cfg)),
        "source": "ssh_probe",
        "unit": "GB",
        "status": "not_applicable",
        "monetary_balance": "not_applicable",
        "supports": {"balance": False, "usage": False, "reset": False, "expiration": False, "memory": True},
        "remaining": None,
        "used": None,
        "total": None,
        "billed_cost": None,
        "resets_at": None,
        "expires_at": None,
        "observed_at": now,
        "freshness": info.get("freshness", "live"),
        "devices": devices,
        "error": None,
    }


def run_script(python, script, args, pip, runner="host", docker_image="", docker_network="none"):
    if runner == "docker":
        return docker_run_script(script, args, pip, docker_image, docker_network)
    py = shell_path(python)
    lines = [
        "#!/bin/bash",
        'cd "$(dirname "$0")"',
        'export GPUPOOL_OUTPUT_DIR="$PWD/outputs"',
        "mkdir -p outputs",
    ]
    if pip:
        lines.append(f"{py} -m pip install -q {shlex.join(pip)} || {{ echo 99 > exit_code; exit 99; }}")
    lines.append(f"{py} {shlex.join([script, *args])}")
    lines.append("echo $? > exit_code")
    return "\n".join(lines) + "\n"


def docker_run_script(script, args, pip, image, network="none"):
    """Run a job inside a GPU container mounting only the job folder (no $HOME or host creds)."""
    inner = []
    if pip:
        inner.append(f"python3 -m pip install -q {shlex.join(pip)}")
    inner.append(f"python3 {shlex.join([script, *args])}")
    inner_cmd = " && ".join(inner)
    img = shlex.quote(image or "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")
    net = shlex.quote(network or "none")
    lines = [
        "#!/bin/bash",
        'cd "$(dirname "$0")"',
        "mkdir -p outputs",
        "rm -f container.cid",
        (
            f'docker run --rm --gpus all --network {net} --cidfile "$PWD/container.cid" '
            f'--user "$(id -u):$(id -g)" -v "$PWD:/job" -w /job '
            f'-e GPUPOOL_OUTPUT_DIR=/job/outputs -e PYTHONUNBUFFERED=1 -e HOME=/tmp '
            f'{img} bash -lc {shlex.quote(inner_cmd)}'
        ),
        "echo $? > exit_code",
    ]
    return "\n".join(lines) + "\n"


def submit(cfg, job_id, gpu, workdir, script, args, pip, hours, vram=0, provider_id=""):
    section = cfg["spark"]
    stage = job_dir(job_id) / "spark"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(workdir, stage, ignore=shutil.ignore_patterns(".git", ".venv", "venv", "outputs"))
    (stage / "run.sh").write_text(
        run_script(
            section["python"], script, args, pip,
            runner=section.get("runner", "host"),
            docker_image=section.get("docker_image", ""),
            docker_network=section.get("docker_network", "none"),
        )
    )

    remote = remote_dir(cfg, job_id)
    qremote = shell_path(remote)
    ssh(cfg, f"mkdir -p {qremote}")
    rsync(f"{stage}/", f"{section['host']}:{remote}/")
    # All three fds redirected and the background launch kept out of a
    # backgrounded subshell, so ssh returns at once instead of waiting
    # for the job. setsid gives the job its own process group for cancel.
    ssh(cfg, f"cd {qremote} && {{ setsid nohup bash run.sh > run.log 2>&1 < /dev/null & echo $! > pid; }}")
    return remote


def status(cfg, job):
    qremote = shell_path(job["remote_ref"])
    lines = ssh(cfg, f"if [ -f {qremote}/exit_code ]; then cat {qremote}/exit_code; "
                     f"elif [ ! -s {qremote}/pid ]; then echo missing; "
                     f"elif kill -0 \"$(cat {qremote}/pid)\" 2>/dev/null; then echo running; "
                     f"else echo lost; fi").strip().splitlines()
    out = lines[-1].strip() if lines else ""
    if out in ("running", "missing"):
        return out
    if out == "lost":
        return "failed"
    return "done" if out == "0" else "failed"


def ended_at(cfg, job):
    """When run.sh wrote exit_code, by the remote host's clock."""
    qremote = shell_path(job["remote_ref"])
    out = ssh(cfg, f"stat -c %Y {qremote}/exit_code", timeout=30).strip()
    return float(out.splitlines()[-1])


def logs(cfg, job, tail=100):
    qremote = shell_path(job["remote_ref"])
    return ssh(cfg, f"tail -n {int(tail)} {qremote}/run.log", check=False)


def fetch(cfg, job, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rsync(f"{cfg['spark']['host']}:{job['remote_ref']}/outputs/", f"{dest}/")
    return dest


def cancel(cfg, job):
    qremote = shell_path(job["remote_ref"])
    # Stop container if running in docker mode, then terminate the host process group.
    out = ssh(
        cfg,
        f"if [ -s {qremote}/container.cid ]; then docker stop -t 10 \"$(cat {qremote}/container.cid)\" 2>/dev/null; fi; "
        f"kill -TERM -- -\"$(cat {qremote}/pid)\" 2>/dev/null; "
        f"echo 130 > {qremote}/exit_code; echo ok",
        check=False,
    )
    if "ok" not in out:
        raise BackendError(out)
