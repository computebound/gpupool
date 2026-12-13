"""gpupool command line. Every command takes --json for agents."""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import ledger, router
from .backends import BACKENDS, BackendError
from .config import CONFIG_PATH, budget_of, load_config


# --- output helpers ------------------------------------------------------

def emit(args, data, text):
    if args.json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(text)


def job_to_dict(job):
    row = dict(job)
    for key in ("started_at", "ended_at"):
        if row.get(key):
            row[key] = datetime.fromtimestamp(row[key]).isoformat(timespec="seconds")
    return row


def rate_for(cfg, backend, gpu):
    return cfg[backend].get("rate", {}).get(gpu, 0.0)


# --- commands ------------------------------------------------------------

def cmd_init(args, cfg, conn):
    if CONFIG_PATH.exists() and not args.force:
        print(f"{CONFIG_PATH} exists; use --force to overwrite")
        return 1
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parent / "config.example.toml", CONFIG_PATH)
    print(f"wrote {CONFIG_PATH}")
    return 0


def cmd_doctor(args, cfg, conn):
    checks = []
    for tool in ("ssh", "rsync", "kaggle", "colab", "modal"):
        checks.append((tool, "ok" if shutil.which(tool) else "MISSING"))
    kaggle_creds = Path("~/.kaggle/kaggle.json").expanduser().exists()
    checks.append(("kaggle credentials", "ok" if kaggle_creds else "MISSING ~/.kaggle/kaggle.json"))
    modal_creds = Path("~/.modal.toml").expanduser().exists()
    checks.append(("modal token", "ok" if modal_creds else "MISSING: run `modal setup`"))
    try:
        BACKENDS["spark"].ssh(cfg, "nvidia-smi --query-gpu=name --format=csv,noheader")
        checks.append(("spark ssh + nvidia-smi", "ok"))
    except BackendError as err:
        checks.append(("spark ssh + nvidia-smi", f"FAILED: {str(err).splitlines()[0]}"))
    text = "\n".join(f"{name:28} {state}" for name, state in checks)
    emit(args, dict(checks), text)
    return 0


def cmd_budget(args, cfg, conn):
    rows = []
    for backend in cfg["order"]:
        budget = budget_of(cfg, backend)
        if budget is None:
            rows.append({"backend": backend, "budget": "unlimited",
                         "running": len(ledger.running_jobs(conn, backend))})
            continue
        amount, unit, period = budget
        used = ledger.spent(conn, backend, period)
        held = ledger.reserved(conn, backend, cfg[backend].get("rate", {}))
        rows.append({"backend": backend, "unit": unit, "period": period, "budget": amount,
                     "used": round(used, 2), "held_by_running": round(held, 2),
                     "left": round(amount - used - held, 2)})
    lines = []
    for row in rows:
        if row["budget"] == "unlimited":
            lines.append(f"{row['backend']:7} unlimited, {row['running']} running")
        else:
            lines.append(f"{row['backend']:7} {row['left']:8.1f} {row['unit']} left of {row['budget']} "
                         f"per {row['period']} (used {row['used']}, held {row['held_by_running']})")
    lines.append("Ledger numbers are estimates. Real balances: `colab usage`, kaggle.com/settings, modal.com/usage")
    emit(args, rows, "\n".join(lines))
    return 0


def request_from(args):
    return router.Request(vram_gb=args.vram, hours=args.hours, gpu=args.gpu or "",
                          backend=args.backend or "", allow_spend=args.allow_spend)


def plan_text(result):
    lines = []
    for backend, reason in result.skipped:
        lines.append(f"  skip {backend}: {reason}")
    if result.choice:
        c = result.choice
        lines.append(f"  -> {c.backend} / {c.gpu}, est. cost {c.cost:.2f} {c.unit}")
    else:
        lines.append("  -> nothing fits. Shorten the job, lower --vram, or pass --allow-spend for Modal.")
    return "\n".join(lines)


def cmd_plan(args, cfg, conn):
    result = router.plan(conn, cfg, request_from(args))
    data = {"choice": asdict(result.choice) if result.choice else None,
            "skipped": [{"backend": b, "reason": r} for b, r in result.skipped]}
    emit(args, data, plan_text(result))
    return 0 if result.choice else 2


def cmd_submit(args, cfg, conn):
    workdir = Path(args.workdir).resolve()
    if not (workdir / args.script).exists():
        print(f"{args.script} not found in {workdir}", file=sys.stderr)
        return 1

    result = router.plan(conn, cfg, request_from(args))
    if result.choice is None:
        emit(args, {"error": "no backend fits",
                    "skipped": [{"backend": b, "reason": r} for b, r in result.skipped]},
             plan_text(result))
        return 2
    choice = result.choice
    if args.dry_run:
        emit(args, {"dry_run": True, "choice": asdict(choice)}, plan_text(result))
        return 0

    job_id = ledger.new_job_id()
    backend = BACKENDS[choice.backend]
    try:
        ref = backend.submit(cfg, job_id, choice.gpu, workdir, args.script, args.script_args,
                             args.pip, args.hours)
    except BackendError as err:
        print(f"submit to {choice.backend} failed: {err}", file=sys.stderr)
        return 1
    ledger.add_job(conn, job_id, choice.backend, choice.gpu, args.script, args.hours, ref)
    emit(args, {"job": job_id, "backend": choice.backend, "gpu": choice.gpu, "ref": ref,
                "est_cost": choice.cost, "unit": choice.unit},
         f"{job_id} submitted to {choice.backend}/{choice.gpu} ({ref})\n"
         f"next: gpupool status {job_id} | gpupool logs {job_id} | gpupool fetch {job_id}")
    return 0


def refresh(cfg, conn, job):
    """Ask the backend about a running job; record it in the ledger if it ended."""
    if job["status"] != "running":
        return job["status"]
    state = BACKENDS[job["backend"]].status(cfg, job)
    if state != "running":
        ledger.finish_job(conn, job["id"], state, rate_for(cfg, job["backend"], job["gpu"]))
    return state


def cmd_status(args, cfg, conn):
    jobs = [ledger.get_job(conn, args.job)] if args.job else \
        [j for j in ledger.list_jobs(conn, 100) if j["status"] == "running"]
    if args.job and jobs[0] is None:
        print(f"no job {args.job}", file=sys.stderr)
        return 1
    rows = []
    for job in jobs:
        try:
            state = refresh(cfg, conn, job)
        except BackendError as err:
            state = f"unknown ({str(err).splitlines()[0]})"
        rows.append(job_to_dict(ledger.get_job(conn, job["id"])) | {"status": state})
    text = "\n".join(f"{r['id']}  {r['backend']:6} {r['gpu']:5} {r['status']}" for r in rows) \
        or "no running jobs"
    emit(args, rows, text)
    return 0


def cmd_jobs(args, cfg, conn):
    rows = [job_to_dict(j) for j in ledger.list_jobs(conn, args.limit)]
    text = "\n".join(f"{r['id']}  {r['backend']:6} {r['gpu']:5} {r['status']:9} "
                     f"cost {r['cost'] or 0:.2f}  {r['script']}" for r in rows) or "no jobs"
    emit(args, rows, text)
    return 0


def get_or_fail(conn, job_id):
    job = ledger.get_job(conn, job_id)
    if job is None:
        raise SystemExit(f"no job {job_id}")
    return job


def cmd_logs(args, cfg, conn):
    job = get_or_fail(conn, args.job)
    print(BACKENDS[job["backend"]].logs(cfg, job, args.tail))
    return 0


def cmd_fetch(args, cfg, conn):
    job = get_or_fail(conn, args.job)
    dest = Path(args.dest or f"results/{job['id']}").resolve()
    path = BACKENDS[job["backend"]].fetch(cfg, job, dest)
    emit(args, {"job": job["id"], "path": str(path)}, f"outputs in {path}")
    return 0


def cmd_cancel(args, cfg, conn):
    job = get_or_fail(conn, args.job)
    BACKENDS[job["backend"]].cancel(cfg, job)
    ledger.finish_job(conn, job["id"], "cancelled", rate_for(cfg, job["backend"], job["gpu"]))
    print(f"{job['id']} cancelled")
    return 0


def cmd_adjust(args, cfg, conn):
    ledger.adjust(conn, args.backend, args.amount, args.note)
    print(f"recorded {args.amount:+} on {args.backend}")
    return 0


# --- parser --------------------------------------------------------------

def add_request_flags(p):
    p.add_argument("--vram", type=float, default=0, help="minimum GPU memory in GB")
    p.add_argument("--hours", type=float, default=1.0, help="estimated run time")
    p.add_argument("--gpu", help="exact GPU: t4 l4 a10 l40s a100 h100 g4 gb10")
    p.add_argument("--backend", choices=list(BACKENDS), help="force a backend")
    p.add_argument("--allow-spend", action="store_true", help="let Modal bill past the free credit")


def build_parser():
    parser = argparse.ArgumentParser(prog="gpupool", description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="write a starter config")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)

    sub.add_parser("doctor", help="check CLIs, credentials, Spark ssh").set_defaults(func=cmd_doctor)
    sub.add_parser("budget", help="budget left per backend").set_defaults(func=cmd_budget)

    p = sub.add_parser("plan", help="where would a job go, and why")
    add_request_flags(p)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("submit", help="run a script on the best backend")
    p.add_argument("script", help="script path, relative to --workdir")
    p.add_argument("script_args", nargs="*", help="arguments for the script (put after --)")
    p.add_argument("--workdir", default=".", help="folder shipped with the job")
    p.add_argument("--pip", nargs="*", default=[], help="packages to pip install first")
    p.add_argument("--dry-run", action="store_true")
    add_request_flags(p)
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("status", help="refresh running jobs (or one job)")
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

    p = sub.add_parser("cancel", help="stop a job")
    p.add_argument("job")
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("adjust", help="correct the ledger to match a real balance")
    p.add_argument("backend", choices=[b for b in BACKENDS if b != "spark"])
    p.add_argument("amount", type=float, help="units used (+) or refunded (-)")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_adjust)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config()
    conn = ledger.connect()
    try:
        return args.func(args, cfg, conn)
    except BackendError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
