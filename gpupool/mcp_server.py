"""MCP server (stdio) so any agent can use gpupoold as tools.

Runs on the agent's machine and calls the daemon over HTTP, so set
GPUPOOL_SERVER (and GPUPOOL_TOKEN if the daemon has one). Register with:

    claude mcp add gpupool -e GPUPOOL_SERVER=https://mini.<tailnet>.ts.net -- gpupool mcp
"""

import json

from . import client
from .config import load_config

try:                                        # mcp >= 2
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:                         # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server


INSTRUCTIONS = """GPU jobs for Kedar's research, on a DGX Spark, Kaggle, Colab and Modal.
Call gpu_budget and gpu_plan before gpu_submit. Scripts must write results to
$GPUPOOL_OUTPUT_DIR. Never set allow_spend unless Kedar asked for paid Modal time."""

server = Server("gpupool", instructions=INSTRUCTIONS)
cfg = load_config()


def as_text(data):
    return json.dumps(data, indent=2, default=str)


@server.tool()
def gpu_budget() -> str:
    """Budget left on each backend (Kaggle hours, Colab units, Modal dollars) and running jobs."""
    return as_text(client.budget(cfg))


@server.tool()
def gpu_plan(vram_gb: float = 0, hours: float = 1.0, gpu: str = "", backend: str = "",
             allow_spend: bool = False) -> str:
    """Where a job would run now and why each earlier backend was skipped. Does not submit."""
    return as_text(client.plan(cfg, vram_gb, hours, gpu, backend, allow_spend))


@server.tool()
def gpu_submit(workdir: str, script: str, args: list[str] | None = None,
               pip: list[str] | None = None, vram_gb: float = 0, hours: float = 1.0,
               gpu: str = "", backend: str = "", priority: int = 0,
               allow_spend: bool = False) -> str:
    """Queue a script. workdir is an absolute local folder, shipped whole (minus .git,
    venvs, outputs/). script is relative to workdir. hours should be a real estimate:
    it reserves budget and sets timeouts. Returns the job row; poll with gpu_job."""
    return as_text(client.submit(cfg, workdir, script, args or [], pip or [], vram_gb, hours,
                                 gpu, backend, allow_spend, priority))


@server.tool()
def gpu_jobs(limit: int = 20) -> str:
    """Recent jobs, newest first, with status, backend, cost and any error."""
    return as_text(client.jobs(cfg, limit))


@server.tool()
def gpu_job(job_id: str) -> str:
    """One job's current status and details."""
    return as_text(client.job(cfg, job_id))


@server.tool()
def gpu_logs(job_id: str, tail: int = 100) -> str:
    """Last lines of a job's log. Kaggle logs appear only after the run ends."""
    return client.logs(cfg, job_id, tail)


@server.tool()
def gpu_fetch(job_id: str, dest: str) -> str:
    """Download a finished job's outputs into dest (an absolute local folder)."""
    return str(client.fetch(cfg, job_id, dest))


@server.tool()
def gpu_cancel(job_id: str) -> str:
    """Cancel a queued or running job. Kaggle runs cannot be cancelled from here."""
    return as_text(client.cancel(cfg, job_id))


@server.tool()
def gpu_events(job_id: str = "", limit: int = 50) -> str:
    """What happened to a job (submitted, waiting and why, running, retries, finished),
    or to all jobs if job_id is empty. Read this when a job waits or fails."""
    return as_text(client.events(cfg, job_id, limit))


@server.tool()
def gpu_retry(job_id: str) -> str:
    """Run a finished (failed, cancelled or done) job again as a new job with the same code."""
    return as_text(client.retry(cfg, job_id))


def main():
    server.run()


if __name__ == "__main__":
    main()
