"""gpupool command line. Every command takes --json for agents.

Two modes:
  remote  GPUPOOL_SERVER (or [client] server in the config) is set: commands
          go to gpupoold, which queues, schedules and tracks the jobs.
  local   no server: commands act directly on this machine's ledger.
"""

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import client, ledger, router
from .backends import BACKENDS, BackendError, get_backend
from .backends.common import run as run_command
from .config import CONFIG_PATH, backend_section, load_config


# --- output helpers ------------------------------------------------------

def emit(args, data, text):
    if args.json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(text)


def job_to_dict(job):
    row = dict(job)
    row.pop("spec", None)
    for key in ("started_at", "ended_at", "submitted_at"):
        if isinstance(row.get(key), float):
            row[key] = datetime.fromtimestamp(row[key]).isoformat(timespec="seconds")
    return row


def job_line(row):
    where = f"{row['backend']}/{row['gpu']}" if row.get("backend") else "-"
    line = f"{row['id']}  {row['status']:9} {where:12} cost {row.get('cost') or 0:6.2f}  {row['script']}"
    if row.get("error") and row["status"] in ("queued", "running", "failed"):
        line += f"\n    {row['error']}"
    return line


def rate_for(cfg, backend, gpu):
    return backend_section(cfg, backend).get("rate", {}).get(gpu, 0.0)


def is_remote(cfg):
    return bool(client.server_url(cfg))


# --- setup commands (always local) --------------------------------------

def cmd_init(args, cfg):
    if CONFIG_PATH.exists() and not args.force:
        print(f"{CONFIG_PATH} exists; use --force to overwrite")
        return 1
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parent / "config.example.toml", CONFIG_PATH)
    print(f"wrote {CONFIG_PATH}")
    return 0


def kaggle_credentials():
    """Kaggle accepts kaggle.json, the newer access_token file, or environment variables."""
    folder = Path(os.environ.get("KAGGLE_CONFIG_DIR", "~/.kaggle")).expanduser()
    for name in ("kaggle.json", "access_token"):
        if (folder / name).exists():
            return f"ok ({folder / name})"
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return "ok (environment)"
    return f"MISSING: create a token at kaggle.com/settings and save it in {folder}"


def check_colab():
    """`colab sessions` asks for a login on stdin when there is none; stdin is closed here."""
    try:
        out = run_command(["colab", "sessions"], timeout=60)
    except BackendError as err:
        text = str(err)
        if "authorize" in text or "authorization" in text:
            return "NOT LOGGED IN: run `colab sessions` once in a terminal and follow the link"
        return f"FAILED: {text.splitlines()[0]}"
    return "ok" if out is not None else "FAILED"


def cmd_doctor(args, cfg):
    checks = []
    enabled = {name: cfg.get(name, {}).get("enabled", True) for name in BACKENDS}
    tools = []
    if enabled["spark"]:
        tools.extend(("ssh", "rsync"))
    for name in ("kaggle", "colab", "modal"):
        if enabled[name]:
            tools.append(name)
    for tool in tools:
        checks.append((tool, "ok" if shutil.which(tool) else "MISSING (not on PATH)"))
    if enabled["kaggle"]:
        checks.append(("kaggle credentials", kaggle_credentials()))
    if enabled["colab"] and shutil.which("colab"):
        checks.append(("colab login", check_colab()))
    if enabled["modal"]:
        modal_creds = Path("~/.modal.toml").expanduser().exists() or os.environ.get("MODAL_TOKEN_ID")
        checks.append(("modal token", "ok" if modal_creds else "MISSING: run `modal setup`"))
    if enabled["spark"]:
        info = BACKENDS["spark"].discover(cfg)
        if info.get("error"):
            checks.append(("spark ssh + nvidia-smi", f"FAILED: {info['error']}"))
        else:
            desc = ", ".join(
                f"{g['name']} ({g['vram_free_gb']:.0f} GB free)" if g.get("vram_free_gb") is not None else g["name"]
                for g in info["gpus"]
            )
            checks.append(("spark ssh + nvidia-smi", f"ok, {desc}"))
    for peer_name, psec in (cfg.get("peers") or {}).items():
        if not psec.get("enabled", True):
            continue
        pname = f"peer:{peer_name}"
        mod = get_backend(pname)
        try:
            rep = mod.health(cfg)
            if rep.get("ok"):
                checks.append((pname, f"ok at {psec.get('url')} (v{rep.get('version')})"))
            else:
                checks.append((pname, f"UNHEALTHY: {rep}"))
        except BackendError as err:
            checks.append((pname, f"FAILED: {str(err).splitlines()[0]}"))
    if is_remote(cfg):
        try:
            report = client.health(cfg)
            if report.get("ok"):
                checks.append(("gpupoold", f"ok at {client.server_url(cfg)} (v{report.get('version')}, "
                                           f"last tick {report.get('last_tick_age')} s ago)"))
            else:
                checks.append(("gpupoold", f"UNHEALTHY: {report}"))
        except client.ClientError as err:
            checks.append(("gpupoold", f"FAILED: {err}"))
    text = "\n".join(f"{name:28} {state}" for name, state in checks)
    emit(args, dict(checks), text)
    bad = [state for _name, state in checks if not state.startswith("ok")]
    return 1 if bad else 0


def cmd_health(args, cfg):
    if not is_remote(cfg):
        print("local mode: no daemon configured", file=sys.stderr)
        return 1
    report = client.health(cfg)
    text = ("healthy" if report.get("ok") else "UNHEALTHY") + \
        f"  v{report.get('version')}  last tick {report.get('last_tick_age')} s ago" \
        f"  uptime {report.get('uptime')} s  jobs {report.get('jobs')}"
    if report.get("last_error"):
        text += f"\nlast error: {report['last_error']}"
    emit(args, report, text)
    return 0 if report.get("ok") else 1


def cmd_events(args, cfg):
    if not is_remote(cfg):
        rows = [dict(e) for e in ledger.events(ledger.connect(), args.job, args.limit)]
        for row in rows:
            row["at"] = datetime.fromtimestamp(row["at"]).isoformat(timespec="seconds")
    else:
        rows = client.events(cfg, args.job or "", args.limit)
    lines = [f"{r['at']}  {r['job_id'] or '-':18} {r['kind']:14} {r['message'] or ''}"
             + (f"  [{r['source']}]" if r.get("source") and r["source"] != "scheduler" else "")
             for r in rows]
    emit(args, rows, "\n".join(lines) or "no events")
    return 0


def cmd_retry(args, cfg):
    if not is_remote(cfg):
        print("retry needs the daemon (set GPUPOOL_SERVER or [client] server)", file=sys.stderr)
        return 1
    row = client.retry(cfg, args.job)
    emit(args, row, job_line(row) + f"\nnext: gpupool status {row['id']}")
    return 0


def cmd_serve(args, cfg):
    from .server import serve
    serve(args.host, args.port)
    return 0


def cmd_mcp(args, cfg):
    from .mcp_server import main as mcp_main
    mcp_main()
    return 0


# --- budget and plan -----------------------------------------------------

def budget_text(rows):
    lines = []
    for row in rows:
        backend = row["backend"]
        status = row.get("status", "unknown")
        src = row.get("source") or backend
        fresh = row.get("freshness") or "unknown"
        if status == "not_applicable":
            devs = ", ".join(
                f"{d['name']} ({d['free_gb']:.0f} GB free)" if d.get("free_gb") is not None else d["name"]
                for d in (row.get("devices") or [])
            ) or "host devices"
            lines.append(f"{backend:7} monetary balance: n/a ({devs}), {row['running']} running  [{src}, {fresh}]")
            continue

        unit = row.get("unit", "units")
        if row.get("left") is not None:
            head = f"{row['left']:8.2f} {unit} available"
        else:
            head = f"{status:>16}"
        parts = []
        if row.get("provider_remaining") is not None:
            p = f"provider remaining {row['provider_remaining']}"
            if row.get("provider_total") is not None:
                p += f"/{row['provider_total']}"
            parts.append(p)
        if row.get("provider_used") is not None:
            parts.append(f"provider used {row['provider_used']}")
        if row.get("billed_cost") is not None:
            parts.append(f"billed {row['billed_cost']}")
        if row.get("local_used"):
            parts.append(f"local {row['local_used']}")
        if row.get("pending_unbilled"):
            parts.append(f"pending {row['pending_unbilled']}")
        if row.get("user_cap") is not None:
            parts.append(f"user cap {row['user_cap']} ({row.get('user_cap_left')} left)")
        if row.get("resets_at"):
            parts.append(f"resets {row['resets_at']}")
        if row.get("expires_at"):
            parts.append(f"expires {row['expires_at']}")
        if row.get("error"):
            parts.append(f"error: {row['error']}")
        detail = "; ".join(parts)
        constraint = row.get("limiting_constraint") or status
        lines.append(f"{backend:7} {head}  ({detail})  [{src}, {fresh}, constraint={constraint}]")
    return "\n".join(lines)


def cmd_budget(args, cfg):
    if is_remote(cfg):
        rows = client.budget(cfg)
    else:
        rows = router.budget_rows(ledger.connect(), cfg)
    emit(args, rows, budget_text(rows))
    return 0


def plan_text(data):
    lines = [f"  skip {s['backend']}: {s['reason']}" for s in data["skipped"]]
    choice = data["choice"]
    if choice:
        cost = f"{choice['cost']:.2f} {choice['unit']}" if choice.get("cost") is not None else f"unknown ({choice['unit']})"
        line = f"  -> {choice['backend']} / {choice['gpu']}, est. cost {cost}"
        if choice.get("memory") == "unknown":
            line += " [memory unverified; will check on device]"
        lines.append(line)
        if choice.get("evidence"):
            lines.append(f"     evidence ({choice.get('freshness', 'unknown')}): {choice['evidence']}")
    else:
        lines.append("  -> nothing fits now. Shorten the job, lower --vram, or pass --allow-spend for Modal.")
    return "\n".join(lines)


def local_plan(cfg, args):
    request = router.Request(vram_gb=args.vram, hours=args.hours, gpu=args.gpu or "",
                             backend=args.backend or "", allow_spend=args.allow_spend)
    result = router.plan(ledger.connect(), cfg, request)
    return {"choice": asdict(result.choice) if result.choice else None,
            "skipped": [{"backend": b, "reason": r} for b, r in result.skipped],
            "details": result.details}


def cmd_plan(args, cfg):
    if is_remote(cfg):
        data = client.plan(cfg, args.vram, args.hours, args.gpu or "", args.backend or "",
                           args.allow_spend)
    else:
        data = local_plan(cfg, args)
    emit(args, data, plan_text(data))
    return 0 if data["choice"] else 2


# --- submit --------------------------------------------------------------

def cmd_submit(args, cfg):
    if is_remote(cfg):
        row = client.submit(cfg, args.workdir, args.script, args.script_args, args.pip, args.vram,
                            args.hours, args.gpu or "", args.backend or "", args.allow_spend,
                            args.priority)
        emit(args, row, job_line(row) + f"\nnext: gpupool status {row['id']}")
        return 0
    return local_submit(args, cfg)


def local_submit(args, cfg):
    workdir = Path(args.workdir).resolve()
    if not (workdir / args.script).exists():
        print(f"{args.script} not found in {workdir}", file=sys.stderr)
        return 1
    conn = ledger.connect()
    data = local_plan(cfg, args)
    if data["choice"] is None:
        emit(args, {"error": "no backend fits", **data}, plan_text(data))
        return 2
    choice = data["choice"]
    if args.dry_run:
        emit(args, {"dry_run": True, **data}, plan_text(data))
        return 0

    job_id = ledger.new_job_id()
    ref = get_backend(choice["backend"]).submit(cfg, job_id, choice["gpu"], workdir, args.script,
                                                args.script_args, args.pip, args.hours,
                                                vram=args.vram, provider_id=choice.get("provider_id", ""))
    ledger.add_job(conn, job_id, choice["backend"], choice["gpu"], args.script, args.hours, ref)
    emit(args, {"id": job_id, "backend": choice["backend"], "gpu": choice["gpu"], "ref": ref,
                "est_cost": choice["cost"], "unit": choice["unit"]},
         f"{job_id} submitted to {choice['backend']}/{choice['gpu']} ({ref})\n"
         f"next: gpupool status {job_id} | gpupool logs {job_id} | gpupool fetch {job_id}")
    return 0


# --- jobs ----------------------------------------------------------------

def local_refresh(cfg, conn, job):
    """Ask the backend about a running job; record it in the ledger if it ended."""
    if job["status"] != "running":
        return
    state = get_backend(job["backend"]).status(cfg, job)
    if state != "running":
        ledger.finish_job(conn, job["id"], state, rate_for(cfg, job["backend"], job["gpu"]))


def cmd_status(args, cfg):
    if is_remote(cfg):
        if args.job:
            rows = [client.job(cfg, args.job)]
        else:
            rows = [r for r in client.jobs(cfg, 100) if r["status"] in ("queued", "dispatching", "running")]
    else:
        conn = ledger.connect()
        if args.job:
            jobs = [ledger.get_job(conn, args.job)]
            if jobs[0] is None:
                print(f"no job {args.job}", file=sys.stderr)
                return 1
        else:
            jobs = [j for j in ledger.list_jobs(conn, 100) if j["status"] == "running"]
        for job in jobs:
            local_refresh(cfg, conn, job)
        rows = [job_to_dict(ledger.get_job(conn, j["id"])) for j in jobs]
    rows = [job_to_dict(r) for r in rows]
    emit(args, rows, "\n".join(job_line(r) for r in rows) or "no queued or running jobs")
    return 0


def cmd_jobs(args, cfg):
    if is_remote(cfg):
        rows = client.jobs(cfg, args.limit)
    else:
        rows = ledger.list_jobs(ledger.connect(), args.limit)
    rows = [job_to_dict(r) for r in rows]
    emit(args, rows, "\n".join(job_line(r) for r in rows) or "no jobs")
    return 0


def local_job(job_id):
    conn = ledger.connect()
    job = ledger.get_job(conn, job_id)
    if job is None:
        raise SystemExit(f"no job {job_id}")
    return conn, job


def cmd_logs(args, cfg):
    if is_remote(cfg):
        print(client.logs(cfg, args.job, args.tail))
    else:
        _conn, job = local_job(args.job)
        print(get_backend(job["backend"]).logs(cfg, job, args.tail))
    return 0


def cmd_fetch(args, cfg):
    dest = Path(args.dest or f"results/{args.job}").resolve()
    if is_remote(cfg):
        path = client.fetch(cfg, args.job, dest)
    else:
        _conn, job = local_job(args.job)
        path = get_backend(job["backend"]).fetch(cfg, job, dest)
    emit(args, {"job": args.job, "path": str(path)}, f"outputs in {path}")
    return 0


def cmd_cancel(args, cfg):
    if is_remote(cfg):
        client.cancel(cfg, args.job)
    else:
        conn, job = local_job(args.job)
        get_backend(job["backend"]).cancel(cfg, job)
        ledger.finish_job(conn, job["id"], "cancelled", rate_for(cfg, job["backend"], job["gpu"]))
    print(f"{args.job} cancelled")
    return 0


def cmd_adjust(args, cfg):
    if is_remote(cfg):
        client.adjust(cfg, args.backend, args.amount, args.note)
    else:
        ledger.adjust(ledger.connect(), args.backend, args.amount, args.note)
    print(f"recorded {args.amount:+} on {args.backend}")
    return 0


# --- parser --------------------------------------------------------------

def add_request_flags(p):
    p.add_argument("--vram", type=float, default=0, help="minimum GPU memory in GB")
    p.add_argument("--hours", type=float, default=1.0, help="estimated run time")
    p.add_argument("--gpu", help="exact GPU: t4 l4 a10 l40s a100 h100 gb10 ...")
    p.add_argument("--backend", help="force a backend (e.g. spark, kaggle, colab, modal, peer:<name>)")
    p.add_argument("--allow-spend", action="store_true", help="let Modal bill past the free credit")


def build_parser():
    parser = argparse.ArgumentParser(prog="gpupool", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="write a starter config")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)

    sub.add_parser("doctor", help="check CLIs, logins, Spark ssh, daemon").set_defaults(func=cmd_doctor)
    sub.add_parser("health", help="is the daemon up and scheduling").set_defaults(func=cmd_health)

    p = sub.add_parser("serve", help="run gpupoold (the control plane)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=cmd_serve)

    sub.add_parser("mcp", help="run the MCP server (stdio) for agents").set_defaults(func=cmd_mcp)

    sub.add_parser("budget", help="budget left per backend").set_defaults(func=cmd_budget)

    p = sub.add_parser("plan", help="where would a job go, and why")
    add_request_flags(p)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("submit", help="run a script on the best backend")
    p.add_argument("script", help="script path, relative to --workdir")
    p.add_argument("script_args", nargs="*", help="arguments for the script (put after --)")
    p.add_argument("--workdir", default=".", help="folder shipped with the job")
    p.add_argument("--pip", nargs="*", default=[], help="packages to pip install first")
    p.add_argument("--priority", type=int, default=0, help="higher runs first (daemon mode)")
    p.add_argument("--dry-run", action="store_true", help="plan only (local mode)")
    add_request_flags(p)
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("status", help="queued and running jobs, or one job")
    p.add_argument("job", nargs="?")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("jobs", help="recent jobs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_jobs)

    p = sub.add_parser("logs", help="job log tail")
    p.add_argument("job")
    p.add_argument("--tail", type=int, default=100)
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("fetch", help="download a job's outputs")
    p.add_argument("job")
    p.add_argument("--dest")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("events", help="what happened to a job (or to all jobs), and who asked")
    p.add_argument("job", nargs="?")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_events)

    p = sub.add_parser("retry", help="run a finished job again as a new job")
    p.add_argument("job")
    p.set_defaults(func=cmd_retry)

    p = sub.add_parser("cancel", help="stop a job")
    p.add_argument("job")
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("adjust", help="correct the ledger to match a real balance")
    p.add_argument("backend", choices=[b for b in BACKENDS if b != "spark"])
    p.add_argument("amount", type=float, help="units used (+) or refunded (-)")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_adjust)
    return parser


def add_own_bin_to_path():
    """gpupool is often run through a link (/opt/homebrew/bin/gpupool) from a
    shell that does not have the venv on PATH. The kaggle, colab and modal
    CLIs live next to our own python, so put that folder on PATH."""
    own_bin = str(Path(sys.executable).parent)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if own_bin not in parts:
        os.environ["PATH"] = os.pathsep.join([own_bin, *parts])


def main(argv=None):
    add_own_bin_to_path()
    args = build_parser().parse_args(argv)
    cfg = load_config()
    try:
        return args.func(args, cfg)
    except (BackendError, client.ClientError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
