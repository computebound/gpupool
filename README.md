# gpupool

A small control plane for the GPUs I can use for free or have prepaid. Agents submit jobs to
it, and it queues them, picks a backend, runs them, tracks spend, and keeps the outputs.

| backend | hardware | budget | limits |
|---|---|---|---|
| spark | DGX Spark (GB10, ~120 GB unified) over ssh | free | 1 job at a time |
| kaggle | 2× T4 16 GB | ~30 h / week | 12 h sessions, no cancel, logs after the run |
| colab | T4, L4, A100-40G, H100 | 200 compute units / month (Google AI Pro) | 12 h; the daemon holds the session |
| modal | T4 … H100 | $30 / month credit | refuses to bill past the credit without `--allow-spend` |

```
 laptop / agents                       Mac mini (always on)                 compute
 ───────────────                       ────────────────────                 ───────
 gpupool CLI  ─┐                       gpupoold                       ┌──> DGX Spark (ssh)
 gpupool mcp  ─┼── HTTPS (Tailscale) ─> ├ queue + priorities           ├──> Kaggle kernels
 Claude/Codex ─┘                       ├ scheduler (every 15 s)  ─────┼──> Colab CLI sessions
                                       ├ ledger (SQLite)              └──> Modal apps
                                       ├ outputs per job
 phone <── ntfy ─────────────────────  └ dashboard at /
```

## How scheduling works

- Each job asks for memory (`--vram`), time (`--hours`) and optionally a GPU or backend.
- The router tries **spark → kaggle → colab → modal** and takes the first one with a GPU that
  has enough memory, a long enough session, and budget left. The order is in the config.
  For the Spark it also asks over ssh how much memory is free right now, since other work
  (vLLM servers) shares the GB10's memory.
- Nothing fits now (Spark busy or full, budgets low, host down): the job **waits in the
  queue**. The reason is shown on the job.
- Nothing can ever fit (more memory than any GPU, longer than every session cap, more than a
  whole budget): the job **fails at once** with the reason.
- A backend rejects the submit (quota, auth, outage): the job goes back in the queue, the next
  backend is tried at once, and the refusing one is retried after 2, then 4 minutes. After
  three refusals it is dropped for that job. The job fails only when no backend is left.
- Higher `--priority` goes first, then oldest first.
- Script failures are not retried: a bug fails the same way everywhere.
- When a job ends, the daemon charges it (`wall-clock × rate`), pulls its outputs into
  `~/.local/share/gpupool/jobs/<id>/outputs`, and sends an ntfy push if configured.

## Reliability

gpupoold is meant to run unattended. What it does about failures:

| Failure | What happens |
|---|---|
| gpupoold crashes or is killed | launchd restarts it within seconds. Running jobs keep running; the scheduler picks them up again. Colab and Modal drivers live in their own process group and survive the restart. |
| Crash, or a submit command that times out | The job is written as `dispatching`, with the name it will have on the backend, before the submit call. Afterwards the backend is asked: if it has the job, the job is marked running; if not, it goes back in the queue. It is never sent twice. |
| A second `gpupool serve` on the same Mac | It refuses to start: one daemon holds a lock on the ledger. |
| Two requests act on one job | Every change to a job holds one lock; a job is never submitted twice. |
| A backend command hangs (ssh to a host that went away) | Every command has a time limit (5 min by default, 30 min for big transfers). |
| Scheduler thread dies or a tick hangs | A watchdog exits the process and launchd starts a fresh one. `GET /healthz` reports it (503 when unhealthy). |
| Backend unreachable while a job runs | The job stays `running` and is checked again each tick. After `lost_after_minutes` (default 180) without an answer, counted only while the daemon is up, it is marked failed ("lost") and its slot and budget are released. |
| Daemon down when a job ends | The charge uses the time the backend says the job ended (Spark, Colab, Modal), not the time the daemon noticed. |
| Mac reboots during a Colab job | The driver is gone, so the job is marked failed, and the Colab session is stopped so it stops spending units. Driver pids are tied to the boot, so a reused pid is never mistaken for a driver. |
| Mac reboots during a Modal job | The detached Modal app keeps running; the daemon checks `modal app list` and collects the outputs from the volume. |
| Ledger damaged or deleted | A copy is saved once a day in `~/.local/share/gpupool/backups/` (14 kept). |

Everything that happens to a job is recorded with who asked for it: `gpupool events <job>`,
or `gpupool events` for all jobs. "Who" is what the client reports (user@host and the program
that ran `gpupool`); it is for your own bookkeeping, not proof of identity. The daemon log is `~/Library/Logs/gpupoold.log`, rotated at
5 MB with 5 files kept; crashes and anything printed go to `~/Library/Logs/gpupoold.stdio.log`.

## Install the control plane (Mac mini)

```bash
git clone https://github.com/computebound/gpupool && cd gpupool
./scripts/install-macos.sh
```

The script creates `~/.gpupool-venv` with gpupool and the Kaggle, Colab and Modal CLIs.
It writes `~/.config/gpupool/config.toml` with a random API token, installs a launchd
agent (`com.computebound.gpupoold`) that restarts on crash and at login, and links `gpupool`
into `/opt/homebrew/bin` so every shell and agent on the Mac can run it. If port 8765 is
taken, set `server.port` and `client.server` in the config first; the installer reads them.

Then, on the mini, set up each backend once:

- **spark**: `Host spark` in `~/.ssh/config`, key login with no passphrase prompt (launchd
  has no terminal). Set `spark.python` to a venv python on the Spark if the system python is locked.
- **kaggle**: create a token at kaggle.com/settings and save it in `~/.kaggle/` (either the
  older `kaggle.json` or the newer `access_token` file). With `access_token`, also set
  `kaggle.username` in the config. The account must be phone-verified for GPUs.
- **colab**: run `~/.gpupool-venv/bin/colab sessions` once in a terminal; it prints a Google
  link, and you paste the code back. Use the Google AI Pro account. (`colab auth` is a
  different command: it logs in *on the VM*.)
- **modal**: `~/.gpupool-venv/bin/modal setup`. If jobs fail with "Image builder version
  2024.10 is no longer supported", add `image_builder_version = "2025.06"` to your profile
  in `~/.modal.toml`.
- `tailscale serve --bg 8765` to reach it from your other machines, and
  `sudo pmset -a sleep 0` so it never sleeps.
- For pushes to your phone, set `server.ntfy_url` and subscribe to the topic in the ntfy app.

Check with `~/.gpupool-venv/bin/gpupool doctor`.

## Use it from anywhere

```bash
pip install -e '.[mcp]'                                  # on the laptop
export GPUPOOL_SERVER=https://<mini>.<tailnet>.ts.net
export GPUPOOL_TOKEN=<server.token from the mini's config>

gpupool budget
gpupool plan --vram 24 --hours 2
gpupool submit train.py --workdir . --vram 24 --hours 2 --pip transformers --priority 1 -- --lr 1e-4
gpupool status            # queued + running
gpupool jobs
gpupool logs <job>
gpupool fetch <job>       # -> results/<job>/
gpupool events <job>      # what happened, when, and who asked
gpupool retry <job>       # run a finished job again with the same code
gpupool cancel <job>
gpupool health            # is the daemon up and scheduling
gpupool adjust colab 12 --note "colab usage said 12 more units used"
```

Every command takes `--json`. The job's script gets `GPUPOOL_OUTPUT_DIR`, and only that
folder comes back. Without `GPUPOOL_SERVER`, the CLI runs in local mode: no daemon, no
queue, its own ledger.

The dashboard is at `https://<mini>.<tailnet>.ts.net/`.

## Agents

- **MCP** (any agent): `claude mcp add gpupool -e GPUPOOL_SERVER=... -e GPUPOOL_TOKEN=... -- gpupool mcp`.
  The tools are `gpu_budget`, `gpu_plan`, `gpu_submit`, `gpu_jobs`, `gpu_job`, `gpu_logs`,
  `gpu_fetch`, `gpu_cancel`, `gpu_events` and `gpu_retry`.
- **Claude Code plugin**: `/plugin marketplace add computebound/gpupool`, then
  `/plugin install gpupool@computebound`. You get the skill plus the MCP server, which
  reads `GPUPOOL_SERVER` and `GPUPOOL_TOKEN` from your environment.
- Codex and others: `AGENTS.md`.

## Code map

- `router.py`: picks backend and GPU, and computes budget rows.
- `ledger.py`: SQLite. Holds jobs, the queue, and spend. Kaggle uses a rolling 7-day window,
  Colab and Modal the calendar month.
- `scheduler.py`: one `tick` refreshes running jobs, then dispatches queued ones.
- `server.py`: FastAPI app, scheduler thread, dashboard.
- `client.py`: HTTP client (standard library only), used by the CLI and MCP server.
- `mcp_server.py`: MCP tools over the client.
- `backends/`: one module per backend with the same five functions
  (`submit`, `status`, `logs`, `fetch`, `cancel`).

## Caveats

- Ledger costs are estimates from public rates in `gpupool/config.py`. Correct the rates in
  the config and the balances with `gpupool adjust`.
- The dashboard has no login. Keep the daemon on localhost and Tailscale, never on a public port.
- If the mini reboots mid-job, running Colab jobs fail (Colab on AI Pro has no background
  execution) and their session is stopped. Spark, Kaggle and Modal jobs carry on.
- Kaggle runs cannot be cancelled from gpupool; stop them on the kernel's web page.
- The daemon reads its config at start. After editing it, restart:
  `launchctl kickstart -k gui/$(id -u)/com.computebound.gpupoold`.
- Tested end to end against stand-in `ssh`, `rsync`, `kaggle` and `colab` commands, not live
  accounts. Run `gpupool submit hello_gpu.py --workdir examples --hours 0.1 --backend <name>`
  on each backend before long jobs.
