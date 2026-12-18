# gpupool

A small, self-hosted control plane for pooling the GPUs you already own or have prepaid access to.
Submit jobs from the CLI, HTTP API, or MCP server; `gpupoold` queues them, routes each job to the
first backend that fits, tracks budget/spend in SQLite, and collects outputs.

| backend | hardware | balance / quota source | limits |
|---|---|---|---|
| `spark` (SSH host) | any SSH Linux GPU box (discrete NVIDIA or unified-memory DGX Spark) | `not_applicable` (live memory via SSH) | 1 job at a time by default |
| `kaggle` | discovered from `kaggle kernels push --help` | live from `kaggle quota --format json` | 12 h sessions, no cancel, logs after the run |
| `colab` | discovered from `colab new --help` | live from `colab usage` | 12 h; the daemon holds the session |
| `modal` | live from `modal billing rates --json` + dynamic specs | usage from `modal billing summary --json` (explicit `spend_cap` or `--allow-spend`) | never allows unauthorized paid overages |

Enable only the backends you use (`enabled = false` under any section in `config.toml`).

```
 laptops / agents                     control-plane host                   compute
 ────────────────                     ──────────────────                   ───────
 gpupool CLI  ─┐                      gpupoold                       ┌──> SSH GPU host
 gpupool mcp  ─┼── HTTPS (Tailscale) ─> ├ queue + priorities         ├──> Kaggle kernels
 HTTP clients ─┘                        ├ scheduler (every 15 s) ────┼──> Colab CLI sessions
                                        ├ ledger (SQLite WAL)        └──> Modal apps
                                        ├ outputs per job
 phone <── ntfy ──────────────────────  └ dashboard at /
```

## How scheduling works

- Each job requests memory (`--vram`), duration (`--hours`), and optionally a specific `--gpu` or `--backend`.
- GPU types and VRAM are **discovered rather than hardcoded**: SSH hosts are probed live (`nvidia-smi` free VRAM on discrete GPUs, falling back to `free -m` on unified-memory GPUs like GB10), Colab and Kaggle accelerators are parsed read-only from their CLI `--help`, and Modal accepts any GPU spec dynamically.
- Planning (`gpupool plan`) is strictly **read-only** and reports evidence, freshness, and uncertainty (`memory: verified | unknown`, `pricing: free | estimated | unknown`).
- When a cloud backend's VRAM variant is unknown before allocation (e.g. Colab A100 40 GB vs 80 GB), the runner verifies GPU identity and free VRAM on the allocated device **before** running `pip install` or user code. Undersized allocations are released immediately, billable probe time is recorded in the ledger, scoped device observations are saved (with TTL, never permanently excluding larger variants), and the job falls back to the next eligible backend.
- The router tries backends in `order` (default: **spark -> kaggle -> colab -> modal**) and picks
  the first enabled backend with a matching GPU, long enough session cap, and enough budget left.
- Nothing fits right now (host busy/full, budgets low, host unreachable): the job **waits in the
  queue** with the reason recorded on the job.
- Nothing can ever fit (unsupported GPU, longer than every session cap, larger than a whole
  budget): the job **fails at once** with the reason.
- A backend refuses a job (capacity, transient outage): the job goes back in the queue uncharged,
  the next eligible backend is tried right away, and the refusing backend cools off for 2 then 4
  minutes (dropped for that job after 3 refusals). Auth/account setup refusals drop that backend for
  the job immediately instead of retrying in a loop.
- Higher `--priority` runs first, then oldest first.
- Script failures are not retried automatically; the primary execution/driver failure is preserved
  even if output collection also fails.
- When a job ends, the daemon charges it (`wall-clock * rate`), collects outputs into
  `~/.local/share/gpupool/jobs/<id>/outputs`, and optionally pushes a notification via ntfy.

## Reliability

`gpupoold` is built to run unattended:

| Failure | What happens |
|---|---|
| `gpupoold` crashes or is killed | `launchd` / `systemd` restarts it within seconds. Running jobs continue; the scheduler picks them up again. Colab and Modal drivers run in their own process group/session and survive restarts. |
| Crash or submit timeout | The job is recorded as `dispatching` with its backend reference *before* submit runs. On the next tick, the backend is queried: if it has the job, it becomes `running`; otherwise it is requeued. Never submitted twice. |
| Second `gpupool serve` on same ledger | Refuses to start (`flock` single-instance lock). |
| Concurrent actions on one job | State changes take one lock and atomic SQLite claims (`rowcount == 1`). |
| Hung backend command | Every command has a timeout (5 min default, 30 min for large transfers). |
| Scheduler thread dies or hangs | A watchdog exits the process so the service manager restarts it. `GET /healthz` reports health (`503` when unhealthy). |
| Backend unreachable mid-job | Job stays `running` and is rechecked each tick. After `lost_after_minutes` (default 180, excluding daemon downtime), it is marked failed (`lost`) and its slot/budget are released. |
| Daemon down when a job ends | Charges use the backend's end timestamp where available, not when the daemon noticed. |
| Host reboots during a Colab job | Driver PIDs are tied to the boot ID (`kern.bootsessionuuid` / `/proc/sys/kernel/random/boot_id`), so a reused PID is never trusted; the Colab session is stopped to stop spending units. |
| Host reboots during a Modal job | The detached Modal app keeps running; `gpupoold` checks `modal app list` and reads an exit-status marker written to the Modal volume so crashed jobs are never misreported as `done`. |
| Ledger damaged or deleted | Daily SQLite backup in `~/.local/share/gpupool/backups/` (14 kept). |

Every state transition and API call is recorded in the `events` table (`gpupool events <job>`).
Logs rotate at 5 MB (5 kept) at `~/Library/Logs/gpupoold.log` on macOS or
`~/.local/share/gpupool/gpupoold.log` on Linux.

## Install the control plane

### macOS (`launchd`)

```bash
git clone https://github.com/computebound/gpupool && cd gpupool
./scripts/install-macos.sh
```

This creates `~/.gpupool-venv` with `gpupool` and backend CLIs, writes `~/.config/gpupool/config.toml`
with a random bearer token, installs the `com.computebound.gpupoold` launchd agent, and symlinks
`gpupool` into `/opt/homebrew/bin` (or `/usr/local/bin`).

### Linux (`systemd`)

```bash
git clone https://github.com/computebound/gpupool && cd gpupool
python3.12 -m venv ~/.gpupool-venv
~/.gpupool-venv/bin/pip install -e ".[all]"
~/.gpupool-venv/bin/gpupool init
# Edit ~/.config/gpupool/config.toml (set server.token, client.server, client.token, enabled backends)
mkdir -p ~/.config/systemd/user
cp scripts/gpupoold.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now gpupoold
```

### Configure the backends you use

Disable any backend you don't have with `enabled = false` in `~/.config/gpupool/config.toml`.

- **SSH GPU host (`[spark]`)**: Add a host alias in `~/.ssh/config` with passphrase-less key login.
  Set `spark.gpus` (e.g. `gpus = { rtx4090 = 24 }`) and `spark.python` if using a remote venv.
  `memory_mode = "auto"` works for both discrete NVIDIA GPUs (`nvidia-smi`) and unified-memory
  systems (`free -m`).
- **Kaggle**: Create an API token at `kaggle.com/settings` and save it under `~/.kaggle/`
  (`kaggle.json` or `access_token`; with `access_token`, also set `kaggle.username`).
- **Colab**: Run `~/.gpupool-venv/bin/colab sessions` once in a terminal to complete Google login.
- **Modal**: Run `~/.gpupool-venv/bin/modal setup`.
- **Remote access**: Expose privately with `tailscale serve --bg 8765` (or an SSH tunnel / WireGuard).
- **Notifications**: Optionally set `server.ntfy_url` for push notifications on job completion.

Verify your setup with:

```bash
gpupool doctor
```

`gpupool doctor` only checks enabled backends.

## Usage

```bash
pip install -e ".[mcp]"                                  # on a client machine
export GPUPOOL_SERVER=https://<host>.<tailnet>.ts.net
export GPUPOOL_TOKEN=<server.token from config.toml>

gpupool budget
gpupool plan --vram 24 --hours 2
gpupool submit train.py --workdir . --vram 24 --hours 2 --pip transformers --priority 1 -- --lr 1e-4
gpupool status            # queued + running
gpupool jobs
gpupool logs <job>
gpupool fetch <job>       # -> results/<job>/
gpupool events <job>      # full event timeline
gpupool retry <job>       # rerun a finished job with the same code
gpupool cancel <job>
gpupool health            # daemon & scheduler health
gpupool adjust colab 12 --note "sync with colab usage"
```

Every command supports `--json`. Scripts receive `$GPUPOOL_OUTPUT_DIR`, and only files written there
are returned by `gpupool fetch`. Without `GPUPOOL_SERVER` (and empty `[client] server`), the CLI
operates in local mode against the local SQLite ledger.

### Dashboard & authentication

When `server.token` is set:
- `/api/*` accepts either the owner token (`server.token`) or a scoped guest/peer token under `[server.clients.<name>]`.
- The HTML dashboard at `/` requires the owner token (Bearer or HTTP Basic with password = `<token>`), unless `dashboard_public = true` is set under `[server]`.
- `/healthz` stays unauthenticated for service monitors.

### Peer Federation (Cluster of Pools)

Multiple `gpupoold` instances can form a federated pool over a private network (such as Tailscale node sharing) without sharing credentials:

1. **On the sharing host**, issue a scoped client token in `~/.config/gpupool/config.toml` and (for SSH hosts) enable Docker sandboxing so guest scripts cannot access host files or credentials:
   ```toml
   [spark]
   runner = "docker"
   docker_image = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
   docker_network = "none"

   [server.clients.teammate]
   token = "<random-token>"
   backends = ["spark"]     # restrict guests to specific backends
   allow_spend = false      # guests can never authorize paid overages
   max_priority = -1        # owner jobs (priority >= 0) always run first
   quota_hours_week = 10.0  # optional rolling 7-day GPU-hour cap
   ```
   Guest tokens can only view/logs/fetch/cancel their own jobs, cannot call `/api/adjust` or view `/`, and forwarded peer requests (`X-Gpupool-Hops: 1`) never re-forward to another peer (preventing routing loops).

2. **On the calling host**, add the peer and include `peer:<name>` in `order`:
   ```toml
   order = ["spark", "peer:teammate", "kaggle", "colab", "modal"]

   [peers.teammate]
   enabled = true
   url = "https://teammate-host.<tailnet>.ts.net"
   token = "<scoped-token-from-teammate>"
   ```
   `gpupool plan`, `gpupool budget`, `gpupool submit`, `gpupool logs`, `gpupool fetch`, `gpupool cancel`, and `gpupool doctor` all work transparently across `peer:<name>` backends.

> **Security & ToS note:** Only share self-hosted GPUs or authorized team/org workspaces; sharing personal consumer cloud accounts may violate provider terms of service. Always use container isolation (`runner = "docker"`) before letting other users execute code on your host.

### MCP server

Any MCP-compatible client can run `gpupool mcp` (stdio) with `GPUPOOL_SERVER` and `GPUPOOL_TOKEN`
in its environment. Exposed tools: `gpu_budget`, `gpu_plan`, `gpu_submit`, `gpu_jobs`, `gpu_job`,
`gpu_logs`, `gpu_fetch`, `gpu_cancel`, `gpu_events`, and `gpu_retry`.

See [AGENTS.md](AGENTS.md) and [skills/gpupool/SKILL.md](skills/gpupool/SKILL.md) for agent usage notes.

## Code map

- `gpupool/router.py`: backend/GPU selection, retry backoff, and budget calculations.
- `gpupool/ledger.py`: SQLite WAL store for jobs, events, queue, and spend.
- `gpupool/scheduler.py`: 15 s tick loop (refresh active jobs, collect outputs, dispatch queued jobs) + watchdog.
- `gpupool/server.py`: FastAPI control plane, streaming output downloads, HTML dashboard.
- `gpupool/client.py`: stdlib-only HTTP client used by the CLI and MCP server.
- `gpupool/mcp_server.py`: stdio MCP wrapper around `client.py`.
- `gpupool/backends/`: uniform adapter interface (`remote_ref`, `submit`, `status`, `logs`, `fetch`, `cancel`).

## Caveats

- Ledger costs are estimates from configurable rates in `gpupool/config.py`; reconcile with
  `gpupool adjust` against actual provider dashboards.
- Keep `gpupoold` on `127.0.0.1` and expose only over a private network (e.g. Tailscale), never
  directly on the public internet.
- Kaggle runs cannot be cancelled via CLI; stop them from the Kaggle web UI.
- You are responsible for ensuring your automated usage complies with the terms of service of
  Kaggle, Google Colab, and Modal.
- After editing `config.toml`, restart the daemon (`launchctl kickstart -k gui/$(id -u)/com.computebound.gpupoold`
  on macOS or `systemctl --user restart gpupoold` on Linux).

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
