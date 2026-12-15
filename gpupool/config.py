"""Load gpupool settings: budgets, rates, and backend options.

Settings live in ~/.config/gpupool/config.toml. Anything missing there
falls back to DEFAULTS below. Rates are rough public figures; edit them
in your config when you learn the real numbers for your account.
"""

import copy
import os
import tomllib
from pathlib import Path


CONFIG_PATH = Path(os.environ.get("GPUPOOL_CONFIG", "~/.config/gpupool/config.toml")).expanduser()
DATA_DIR = Path(os.environ.get("GPUPOOL_HOME", "~/.local/share/gpupool")).expanduser()


DEFAULTS = {
    # Order in which the router tries backends. First one that fits wins.
    # Spark first (already paid for), then Kaggle (weekly quota, use it or
    # lose it), then Colab (monthly compute units), then Modal (credit,
    # then real money).
    "order": ["spark", "kaggle", "colab", "modal"],

    # gpupoold, the daemon (runs on the Mac mini)
    "server": {
        "host": "127.0.0.1",          # put it on the tailnet with `tailscale serve`
        "port": 8765,
        "token": "",                  # if set, clients must send it as a bearer token
        "ntfy_url": "",               # e.g. https://ntfy.sh/<your-topic> for phone pushes
        "interval": 15,               # seconds between scheduler ticks
        "lost_after_minutes": 180,    # a running job whose backend stays unreachable this long is failed
        "log_file": "~/Library/Logs/gpupoold.log",   # rotated at 5 MB, 5 files kept
    },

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
        "max_concurrent": 1,
        "gpus": {"gb10": 120},        # usable unified memory in GB
        "check_memory": True,         # ask the Spark how much memory is free before sending a job
        "reserve_gb": 4,              # keep this much free for the OS
    },

    "kaggle": {
        "enabled": True,
        "username": "",               # read from ~/.kaggle/kaggle.json if empty
        "budget_hours": 30.0,         # per period
        "period": "week",
        "max_session_hours": 12.0,
        "gpus": {"t4": 16},           # 2x T4, 16 GB each
        "accelerator": {"t4": "NvidiaTeslaT4"},
        "rate": {"t4": 1.0},          # quota hours per wall-clock hour
    },

    "colab": {
        "enabled": True,
        "budget_units": 200.0,        # Google AI Pro: 200 compute units / month
        "period": "month",
        "max_session_hours": 12.0,    # no background execution on AI Pro
        # G4 (96 GB) is reported as Pro+/Ultra only; add it here if your plan has it.
        "gpus": {"t4": 15, "l4": 22, "a100": 40, "h100": 80},
        "rate": {"t4": 1.8, "l4": 4.8, "a100": 11.8, "h100": 18.0},
    },

    "modal": {
        "enabled": True,
        "budget_dollars": 30.0,       # Starter plan credit / month
        "period": "month",
        "allow_spend": False,         # never go past the free credit unless true
        "max_session_hours": 24.0,
        "gpus": {"t4": 16, "l4": 24, "a10": 24, "l40s": 48, "a100": 80, "h100": 80},
        "modal_gpu": {"t4": "T4", "l4": "L4", "a10": "A10", "l40s": "L40S",
                      "a100": "A100-80GB", "h100": "H100"},
        "rate": {"t4": 0.59, "l4": 0.80, "a10": 1.10, "l40s": 1.95,
                 "a100": 2.50, "h100": 3.95},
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


def budget_of(cfg, backend):
    """Return (amount, unit, period) for a backend, or None if unlimited."""
    section = cfg[backend]
    if backend == "kaggle":
        return section["budget_hours"], "hours", section["period"]
    if backend == "colab":
        return section["budget_units"], "units", section["period"]
    if backend == "modal":
        return section["budget_dollars"], "dollars", section["period"]
    return None
