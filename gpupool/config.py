"""Load gpupool settings: backend options, optional explicit spending caps,
and daemon settings.

Settings live in ~/.config/gpupool/config.toml. Anything missing there
falls back to DEFAULTS below. Provider GPU inventories, VRAM ceilings,
balances, and quotas are read directly from providers rather than hardcoded
as implicit allowances.
"""

import copy
import os
import sys
import tomllib
from pathlib import Path


CONFIG_PATH = Path(os.environ.get("GPUPOOL_CONFIG", "~/.config/gpupool/config.toml")).expanduser()
DATA_DIR = Path(os.environ.get("GPUPOOL_HOME", "~/.local/share/gpupool")).expanduser()
DEFAULT_LOG_FILE = "~/Library/Logs/gpupoold.log" if sys.platform == "darwin" else str(DATA_DIR / "gpupoold.log")


DEFAULTS = {
    # Order in which the router tries backends. First one that fits wins.
    "order": ["spark", "kaggle", "colab", "modal"],

    # gpupoold, the daemon (runs on an always-on host)
    "server": {
        "host": "127.0.0.1",          # put it on your private network / tailnet
        "port": 8765,
        "token": "",                  # owner token: full access to API and dashboard
        "clients": {},                # optional scoped guest/peer tokens: {name: {token, backends, allow_spend, max_priority, quota_hours_week}}
        "dashboard_public": False,    # set true to serve GET / without auth even when token is set
        "max_bundle_mb": 100,         # max decoded workdir tarball size accepted on POST /api/jobs
        "observation_ttl_seconds": 86400,  # expire cached provider/device observations after 24 h
        "balance_ttl_seconds": 120,        # refresh cached provider balances after 2 min
        "ntfy_url": "",               # e.g. https://ntfy.sh/<your-topic> for phone pushes
        "interval": 15,               # seconds between scheduler ticks
        "lost_after_minutes": 180,    # a running job whose backend stays unreachable this long is failed
        "log_file": DEFAULT_LOG_FILE, # rotated at 5 MB, 5 files kept
    },

    # Federated remote gpupoold peers, referenced in `order` as "peer:<name>".
    # Example: [peers.friend] url = "https://friend.tailnet.ts.net", token = "..."
    "peers": {},

    # where the CLI and MCP server send requests. Empty = run locally, no daemon.
    # GPUPOOL_SERVER / GPUPOOL_TOKEN environment variables override these.
    "client": {
        "server": "",
        "token": "",
    },

    "spark": {
        "enabled": True,
        "host": "spark",              # an ssh alias from ~/.ssh/config
        "remote_root": "~/gpupool-jobs",
        "python": "python3",
        "runner": "host",             # host (direct) | docker (isolated container for guest/peer jobs)
        "docker_image": "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
        "docker_network": "none",     # none (isolated) | bridge (if --pip or downloads are needed)
        "max_concurrent": 1,
        "gpus": {},                   # optional overrides; discovered live via SSH by default
        "check_memory": True,         # ask the host how much memory is free before sending a job
        "memory_mode": "auto",        # auto (nvidia-smi VRAM, else free -m) | vram | unified
        "reserve_gb": 4,              # keep this much free for the OS / overhead
    },

    "kaggle": {
        "enabled": True,
        "username": "",               # read from ~/.kaggle/kaggle.json if empty
        "spend_cap": None,            # optional explicit user cap (hours); None = use live provider quota
        "cap_period": "week",         # period for explicit spend_cap only
        "max_session_hours": 12.0,
        "gpus": {},                   # optional overrides; discovered via `kaggle kernels push --help`
        "accelerator": {},            # optional custom alias -> Kaggle accelerator ID
        "rate": {"t4": 1.0},          # quota hours per wall-clock hour
    },

    "colab": {
        "enabled": True,
        "account": "",                # optional label to scope observations across Google accounts
        "spend_cap": None,            # optional explicit user cap (units); None = use live `colab usage` balance
        "cap_period": "month",        # period for explicit spend_cap only
        "max_session_hours": 12.0,
        "gpus": {},                   # optional overrides; discovered via `colab new --help`
        "rate": {"t4": 1.8, "l4": 4.8, "a100": 11.8, "h100": 18.0},
    },

    "modal": {
        "enabled": True,
        "profile": "",                # optional Modal profile name to scope observations
        "spend_cap": None,            # optional explicit user cap ($); None = require verified credit or allow_spend
        "cap_period": "month",        # period for explicit spend_cap only
        "allow_spend": False,         # never allow unverified/paid overages unless true
        "max_session_hours": 24.0,
        "gpus": {},                   # optional overrides; discovered via `modal billing rates --json` + dynamic
        "modal_gpu": {},              # optional custom alias -> Modal GPU string (e.g. a100 = "A100-80GB")
        "rate": {},                   # optional overrides; live rates read from `modal billing rates --json`
        "volume": "gpupool-outputs",
    },
}


def merge(base, override):
    """Return base updated with override, recursing into nested dicts."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path=None):
    path = Path(path) if path else CONFIG_PATH
    user = {}
    if path.exists():
        with open(path, "rb") as f:
            user = tomllib.load(f)
    return merge(DEFAULTS, user)


def backend_section(cfg, backend):
    """Return the config dict for a local backend or a configured `peer:<name>`."""
    if backend.startswith("peer:"):
        return cfg.get("peers", {}).get(backend[5:], {})
    return cfg.get(backend, {})


def user_cap_of(cfg, backend):
    """Return explicit user-configured cap (amount, unit, period) or None.

    No implicit default allowances exist in DEFAULTS; a cap is returned only
    when the user explicitly configured `spend_cap` (or legacy `budget_*`)
    for that backend.
    """
    section = backend_section(cfg, backend)
    unit_map = {"kaggle": "hours", "colab": "units", "modal": "dollars"}
    legacy_key = {"kaggle": "budget_hours", "colab": "budget_units", "modal": "budget_dollars"}
    unit = section.get("unit") or unit_map.get(backend)
    period = section.get("cap_period") or section.get("period") or "month"

    cap = section.get("spend_cap")
    if cap is None and backend in legacy_key:
        cap = section.get(legacy_key[backend])
    if cap is None:
        return None
    return float(cap), unit or "units", period


def budget_of(cfg, backend):
    """Backward-compatible alias for explicit user_cap_of()."""
    return user_cap_of(cfg, backend)
