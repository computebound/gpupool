---
name: gpupool
description: Run GPU jobs (training, evals, activation extraction, inference) on Kedar's free and prepaid compute — DGX Spark, Kaggle, Colab (Google AI Pro units), Modal credit — through the gpupool CLI. Use whenever a task needs a GPU, or asks how much GPU budget is left.
---

# gpupool: one CLI for the Spark, Kaggle, Colab and Modal

`gpupool` picks a backend for a GPU job, ships the work folder, runs one
script, tracks spend in a local ledger, and brings the outputs back.

Router order (first that fits wins): **spark → kaggle → colab → modal**.
- spark: DGX Spark over ssh, ~120 GB unified memory, free, one job at a time.
- kaggle: 2×T4 16 GB, ~30 h/week, 12 h per session. No cancel. Logs only after the run.
- colab: T4/L4/A100-40G/H100, 200 compute units/month, 12 h cap. A local driver holds
  the session open, so this machine must stay awake.
- modal: anything up to H100, $30/month credit. Will not bill past the credit
  without `--allow-spend`.

## Workflow

1. Check budget and pick a home for the job — always plan before submitting:
   ```bash
   gpupool --json budget
   gpupool --json plan --vram 24 --hours 2
   ```
   `plan` returns the choice and why each earlier backend was skipped.
2. Make the script write results to `$GPUPOOL_OUTPUT_DIR` (default `outputs/`).
   Only that folder comes back.
3. Submit. The work dir is shipped whole (minus .git, venvs, outputs/):
   ```bash
   gpupool --json submit train.py --workdir . --vram 24 --hours 2 --pip transformers -- --lr 1e-4
   ```
   Script arguments go after `--`. Put `--hours` close to the truth: it reserves budget.
4. Poll, read logs, fetch:
   ```bash
   gpupool --json status <job>
   gpupool logs <job> --tail 50
   gpupool fetch <job> --dest results/<job>
   ```
5. If a job is wrong, `gpupool cancel <job>`. On Kaggle, give Kedar the kernel URL instead.

## Rules

- Never pass `--allow-spend` unless Kedar asked for paid Modal time in this conversation.
- Never submit more than one job to the same backend at once unless asked; Kaggle quota
  burns per kernel.
- Prefer small smoke runs (`--hours 0.1`) before long ones on a new backend.
- Kaggle bundles must be under ~900 KB: keep data out of the work dir; download it inside
  the script or use a Kaggle dataset.
- The ledger is an estimate. If Kedar quotes a real balance, record the difference with
  `gpupool adjust <backend> <amount> --note "..."`.
- Forcing a backend: `--backend modal`. Forcing a GPU: `--gpu a100`.
- First-time setup or odd errors: run `gpupool doctor` and report what is missing.
