---
name: gpupool
description: Run GPU jobs (training, evals, activation extraction, inference) on Kedar's free and prepaid compute — DGX Spark, Kaggle, Colab (Google AI Pro units), Modal credit — through gpupoold, his control plane on the Mac mini. Use whenever a task needs a GPU, or asks about GPU budget or job status.
---

# gpupool

gpupoold (on the Mac mini) queues GPU jobs, picks a backend, runs them, tracks spend, and
keeps outputs. Use the MCP tools (`gpu_*`) if they are loaded. Otherwise use the `gpupool`
CLI with `--json`. On the Mac mini itself `gpupool` is on every shell's PATH and already
points at the daemon; elsewhere set `GPUPOOL_SERVER` and `GPUPOOL_TOKEN`.

Router order (first that fits wins): **spark → kaggle → colab → modal**.
- spark: DGX Spark, ~120 GB unified memory shared with other work (vLLM servers often hold
  most of it; the daemon checks free memory before sending a job), free, one job at a time.
- kaggle: 2×T4 16 GB, ~30 h/week, 12 h per session. No cancel. Logs only after the run.
- colab: T4/L4/A100-40G/H100, 200 compute units/month, 12 h cap.
- modal: up to H100, $30/month credit. Will not bill past it without allow_spend.

## Workflow

1. Check what's free and where the job would go:
   `gpu_budget`, `gpu_plan(vram_gb, hours)` — or `gpupool --json budget`, `gpupool --json plan --vram 24 --hours 2`.
2. Make the script write results to `$GPUPOOL_OUTPUT_DIR`. Only that folder comes back.
3. Submit: `gpu_submit(workdir=<abs path>, script="train.py", args=[...], pip=[...], vram_gb=24, hours=2)`,
   or `gpupool --json submit train.py --workdir . --vram 24 --hours 2 --pip transformers -- --lr 1e-4`.
   The work dir is shipped whole, minus .git, venvs and outputs/. Keep data out of it.
4. A job may sit in `queued`: its `error` field says why (for example "spark: busy"). That is
   normal; the daemon dispatches it when something frees up. Don't resubmit. A job that no
   backend can ever run (too much memory, too long) fails at once with the reason.
   `gpu_events(job_id)` / `gpupool events <id>` shows the job's full history.
5. Poll with `gpu_job` / `gpupool --json status <id>` at sensible intervals, minutes for long
   jobs. Read logs with `gpu_logs`. When it's `done`, call `gpu_fetch(job_id, dest)`.
6. A job that failed for an outside reason (lost connection, backend outage) can be rerun
   with the same code: `gpu_retry(job_id)` / `gpupool retry <id>`. Don't retry script bugs.

## Rules

- Never set allow_spend / `--allow-spend` unless Kedar asked for paid Modal time in this conversation.
- Put `hours` close to the truth: it reserves budget and sets timeouts.
- Use `priority` above 0 only for jobs Kedar is waiting on.
- Smoke-test (`hours=0.1`) before a long run on a backend you haven't used in this task.
- Kaggle bundles must be under ~900 KB. Download data inside the script.
- To force a backend or GPU: `backend="modal"`, `gpu="a100"`.
- `gpupool health` says whether the daemon is up. If it is unreachable, say so. Don't fall back to local mode without asking:
  it bypasses the queue and can double-book the Spark.
