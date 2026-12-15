"""Google Colab through the official Colab CLI (`pip install google-colab-cli`).

Google AI Pro has no background execution, so a local driver process
holds the session open: new session -> upload bundle -> exec runner ->
download outputs -> stop. Keep this machine awake until the job ends.

Spends Colab compute units. Check the real balance with `colab usage`.
"""

import sys
import tarfile

from .common import (EXIT_REFUSED, BackendError, driver_ended_at, driver_log, driver_status, job_dir,
                     kill_driver, load_spec, make_bundle, run, runner_source, save_spec, spawn_driver)


GPU_FLAG = {"t4": "T4", "l4": "L4", "a100": "A100", "h100": "H100", "g4": "G4"}
REMOTE_BUNDLE = "/content/gpupool_bundle.tar.gz"
REMOTE_OUTPUTS = "/content/gpupool_outputs.tar.gz"


def session_name(job_id):
    return f"gp-{job_id}"


def remote_ref(cfg, job_id):
    return session_name(job_id)


def submit(cfg, job_id, gpu, workdir, script, args, pip, hours):
    folder = job_dir(job_id)
    (folder / "bundle.tar.gz").write_bytes(make_bundle(workdir))
    save_spec(job_id, {"gpu": gpu, "script": script, "args": list(args), "pip": list(pip),
                       "hours": hours})
    spawn_driver(job_id, [sys.executable, "-m", "gpupool.backends.colab", job_id])
    return session_name(job_id)


def drive(job_id):
    """Blocking. Runs inside the background driver process."""
    spec = load_spec(job_id)
    folder = job_dir(job_id)
    session = session_name(job_id)

    runner = runner_source("/content/src", "/content/outputs", spec["script"], spec["args"],
                           spec["pip"], bundle_path=REMOTE_BUNDLE, exit_with_code=False,
                           stream_output=True)
    runner += (
        "\nwith tarfile.open('" + REMOTE_OUTPUTS + "', 'w:gz') as t:\n"
        "    t.add(OUT, arcname='.')\n"
    )
    (folder / "runner.py").write_text(runner)

    print(f"[gpupool] starting Colab session {session} on {spec['gpu']}", flush=True)
    try:
        run(["colab", "new", "-s", session, "--gpu", GPU_FLAG[spec["gpu"]]], capture=False, timeout=None)
    except BackendError:
        # no capacity or no quota: no session, nothing ran, nothing spent
        print(f"[gpupool] Colab would not allocate {spec['gpu']}; returning the job to the queue", flush=True)
        run(["colab", "stop", "-s", session], check=False, capture=False, timeout=120)
        return EXIT_REFUSED
    exit_code = 1
    try:
        run(["colab", "upload", "-s", session, str(folder / "bundle.tar.gz"), REMOTE_BUNDLE],
            capture=False, timeout=None)
        # `colab exec` gives up after --timeout seconds without output (30 by
        # default). Allow a silence as long as the whole job's time estimate.
        silence = int(spec.get("hours", 1.0) * 3600 * 1.5) + 600
        output = run(["colab", "exec", "-s", session, "-f", str(folder / "runner.py"),
                      "--timeout", str(silence)], check=False, timeout=None)
        print(output, flush=True)
        for line in output.splitlines():
            if line.startswith("GPUPOOL_EXIT="):
                exit_code = int(line.split("=", 1)[1])
        run(["colab", "download", "-s", session, REMOTE_OUTPUTS, str(folder / "outputs.tar.gz")],
            capture=False, timeout=None)
    finally:
        print(f"[gpupool] stopping Colab session {session}", flush=True)
        run(["colab", "stop", "-s", session], check=False, capture=False, timeout=None)
    return exit_code


def status(cfg, job):
    state = driver_status(job["id"])
    if state == "lost":
        # The driver died (reboot, crash) but the Colab session may still be
        # up and spending units. Stop it.
        run(["colab", "stop", "-s", job["remote_ref"]], check=False, timeout=120)
        return "failed"
    return state


def ended_at(cfg, job):
    return driver_ended_at(job["id"])


def logs(cfg, job, tail=100):
    return driver_log(job["id"], tail)


def fetch(cfg, job, dest):
    archive = job_dir(job["id"]) / "outputs.tar.gz"
    if not archive.exists():
        raise BackendError("no outputs yet; the job has not finished or wrote nothing")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    return dest


def cancel(cfg, job):
    kill_driver(job["id"])
    run(["colab", "stop", "-s", job["remote_ref"]], check=False, timeout=120)


if __name__ == "__main__":
    sys.exit(drive(sys.argv[1]))
