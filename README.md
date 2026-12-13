# gpupool

One CLI, plus a Claude Code plugin, that lets agents run GPU jobs on the free and prepaid
compute I already have:

| backend | hardware | budget | limits |
|---|---|---|---|
| spark | DGX Spark (GB10, ~120 GB unified) over ssh | free | 1 job at a time |
| kaggle | 2× T4 16 GB | ~30 h / week | 12 h sessions, no cancel, logs after the run |
| colab | T4, L4, A100-40G, H100 | 200 compute units / month (Google AI Pro) | 12 h, this machine must stay awake |
| modal | T4 … H100 | $30 / month credit | refuses to bill past the credit without `--allow-spend` |

The router tries backends in that order and takes the first one with a GPU that has
enough memory, a session long enough and budget left. `gpupool plan` shows the choice
and why it skipped each earlier backend.

## Setup

```bash
pip install -e '.[clouds]'     # gpupool + kaggle, modal, google-colab-cli
gpupool init                   # writes ~/.config/gpupool/config.toml
```

Then once per backend:

- **spark**: add a `Host spark` entry with key login to `~/.ssh/config`. Set
  `spark.python` to a venv python on the Spark if the system python is locked.
- **kaggle**: put an API token in `~/.kaggle/kaggle.json` (kaggle.com → Settings → API).
  The account must be phone-verified for GPUs.
- **colab**: `colab auth`, signed in with the account that has Google AI Pro.
  `colab usage` shows the real unit balance.
- **modal**: `modal setup`.

`gpupool doctor` checks all of it.

## Use

```bash
gpupool budget
gpupool plan --vram 24 --hours 2
gpupool submit train.py --workdir . --vram 24 --hours 2 --pip transformers -- --lr 1e-4
gpupool status            # refresh all running jobs
gpupool logs <job>
gpupool fetch <job>       # -> results/<job>/
gpupool cancel <job>
gpupool adjust colab 12 --note "colab usage said 12 more units used"
```

Every command takes `--json`. The job's script gets `GPUPOOL_OUTPUT_DIR`; only that
folder comes back.

Smoke test: `gpupool submit hello_gpu.py --workdir examples --hours 0.1`.

## Agents

- Claude Code: `/plugin marketplace add computebound/gpupool`, then
  `/plugin install gpupool@computebound`. The skill is in `skills/gpupool/SKILL.md`.
- Codex and other harnesses: `AGENTS.md` points them at the same instructions.

## How it works

- `gpupool/router.py`: picks backend and GPU.
- `gpupool/ledger.py`: SQLite at `~/.local/share/gpupool/ledger.db`. A job holds
  `est_hours × rate` while running and is charged `wall-clock × rate` when it ends.
  Kaggle uses a rolling 7-day window, Colab and Modal the calendar month.
- `gpupool/backends/`: one module per backend with the same five functions
  (`submit`, `status`, `logs`, `fetch`, `cancel`).
  - spark: rsync + `setsid nohup bash run.sh` over ssh.
  - kaggle: work dir inlined as a base64 tarball into one script kernel (< ~900 KB).
  - colab: a detached local driver runs `colab new / upload / exec / download / stop`.
  - modal: a generated `modal_app.py` per job, `modal run --detach`, outputs on a Volume.

## Caveats

- Ledger costs are estimates from public rates in `gpupool/config.py`. Correct the
  rates in your config, and correct balances with `gpupool adjust`.
- Kaggle's per-week hours float; check kaggle.com/settings.
- Colab's 96 GB G4 is reported as Pro+/Ultra only, so it is off by default.
- Tested against stand-in `ssh`, `rsync`, `kaggle` and `colab` commands, not live
  accounts yet. Run the smoke test on each backend before long jobs.
