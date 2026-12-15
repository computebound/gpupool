# Agent instructions

For any task that needs a GPU, use the `gpupool` CLI. Full instructions:
[skills/gpupool/SKILL.md](skills/gpupool/SKILL.md). Short version:

```bash
gpupool --json plan --vram <GB> --hours <h>        # where would it go
gpupool --json submit <script> --workdir . --vram <GB> --hours <h> [--pip pkgs] -- <script args>
gpupool --json status <job>; gpupool logs <job>; gpupool fetch <job>
```

Scripts write results to `$GPUPOOL_OUTPUT_DIR`. Never pass `--allow-spend` unless asked.
With `GPUPOOL_SERVER` (or `[client] server` in config) set, jobs go through `gpupoold` and
may wait in its queue. `gpupool mcp` exposes the same operations as MCP tools.

Working on gpupool itself: run `pytest` (no network or GPU needed). Keep the code
plain and readable: small functions, no clever one-liners.
