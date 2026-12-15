import io
import json
import subprocess
import sys
import tarfile
import time

import pytest

from gpupool import ledger, router
from gpupool.backends import common, kaggle, spark
from gpupool.config import load_config


@pytest.fixture
def cfg(tmp_path):
    return load_config(tmp_path / "none.toml")


@pytest.fixture
def conn(tmp_path):
    return ledger.connect(tmp_path / "ledger.db")


def test_spark_first_when_idle(cfg, conn):
    result = router.plan(conn, cfg, router.Request(vram_gb=40, hours=3))
    assert result.choice.backend == "spark"


def test_busy_spark_falls_to_kaggle(cfg, conn):
    ledger.add_job(conn, "j1", "spark", "gb10", "a.py", 5)
    result = router.plan(conn, cfg, router.Request(vram_gb=8, hours=2))
    assert result.choice.backend == "kaggle"
    assert result.skipped[0][0] == "spark"


def test_big_memory_prefers_unobserved_over_smaller_observed_kaggle(cfg, conn):
    ledger.add_job(conn, "j1", "spark", "gb10", "a.py", 5)
    # After Kaggle T4 has been freshly observed at 15 GB, a 40 GB job prefers Colab over Kaggle.
    ledger.record_observation(conn, "kaggle", "default", "t4", "Tesla T4|15", vram_gb=15.0, vram_free_gb=14.8)
    result = router.plan(conn, cfg, router.Request(vram_gb=40, hours=2))
    assert result.choice.backend == "colab"


def test_colab_40_and_41_gb_a100_boundary_is_read_only_and_never_hardcoded(cfg, conn, monkeypatch):
    """Issue #4: neither 40 GB nor 41 GB is rejected by a hardcoded Colab A100 ceiling,
    and planning never invokes provisioning commands."""
    import importlib
    from gpupool.backends import colab
    importlib.reload(colab)
    colab.clear_discovery_cache()
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd == ["colab", "new", "--help"]:
            return "--gpu <str> GPU accelerator variant. Supported: T4, L4, G4, H100, A100."
        raise AssertionError(f"planning must not run {cmd}")

    monkeypatch.setattr(colab, "run", fake_run)

    p40 = router.plan(conn, cfg, router.Request(vram_gb=40, hours=0.1, gpu="a100", backend="colab"))
    p41 = router.plan(conn, cfg, router.Request(vram_gb=41, hours=0.1, gpu="a100", backend="colab"))
    assert p40.choice is not None and p40.choice.backend == "colab" and p40.choice.gpu == "a100"
    assert p41.choice is not None and p41.choice.backend == "colab" and p41.choice.gpu == "a100"
    assert p41.choice.memory == "unknown"
    assert p41.choice.freshness in ("live", "cached")
    assert all(c == ["colab", "new", "--help"] for c in calls)


def test_multiple_memory_sizes_under_one_gpu_and_account_scoping(cfg, conn):
    """Issue #4: observing a 40 GB A100 does not permanently exclude 41/80 GB,
    multiple sizes coexist, and observations are scoped to backend + account."""
    from gpupool.backends import colab
    acct = colab.account_id(cfg)
    ledger.record_observation(conn, "colab", acct, "a100", "NVIDIA A100-SXM4-40GB|40",
                              vram_gb=40.0, vram_free_gb=39.5)
    # 41 GB is still allowed on colab/a100 (NOT permanently excluded!)
    p41 = router.plan(conn, cfg, router.Request(vram_gb=41, hours=0.1, gpu="a100", backend="colab"))
    assert p41.choice is not None and p41.choice.gpu == "a100"
    assert "40 GB" in p41.choice.evidence and "larger variants possible" in p41.choice.evidence

    # Observing an 80 GB variant under the same GPU name coexists with the 40 GB variant
    ledger.record_observation(conn, "colab", acct, "a100", "NVIDIA A100-SXM4-80GB|80",
                              vram_gb=80.0, vram_free_gb=79.5)
    p60 = router.plan(conn, cfg, router.Request(vram_gb=60, hours=0.1, gpu="a100", backend="colab"))
    assert p60.choice is not None and "40 GB, 80 GB" in p60.choice.evidence

    # Account restriction on acct A does not block acct B
    ledger.record_observation(conn, "colab", "acct-a", "h100", "account_restriction",
                              eligible="no", reason="not entitled on tier")
    cfg["colab"]["account"] = "acct-a"
    blocked = router.plan(conn, cfg, router.Request(vram_gb=40, hours=0.1, gpu="h100", backend="colab"))
    assert blocked.choice is None
    assert any(d["category"] == "account_restriction" for d in blocked.details)
    cfg["colab"]["account"] = "acct-b"
    allowed = router.plan(conn, cfg, router.Request(vram_gb=40, hours=0.1, gpu="h100", backend="colab"))
    assert allowed.choice is not None and allowed.choice.gpu == "h100"


def test_newly_advertised_accelerators_work_without_source_edits(cfg, conn, monkeypatch):
    """Issue #4: new GPU names advertised by provider CLI help or requested on Modal work dynamically."""
    from gpupool.backends import colab, kaggle
    import importlib
    importlib.reload(colab)
    importlib.reload(kaggle)
    colab.clear_discovery_cache()
    kaggle.clear_discovery_cache()

    monkeypatch.setattr(colab, "run", lambda cmd, **kw: "--gpu Supported: T4, G4, B200.")
    monkeypatch.setattr(kaggle, "run", lambda cmd, **kw: "--accelerator e.g. 'NvidiaL4' or 'NvidiaTeslaT4'. Retired accelerators such as 'NvidiaTeslaP100'.")

    p_colab = router.plan(conn, cfg, router.Request(vram_gb=80, hours=0.1, gpu="b200", backend="colab"))
    assert p_colab.choice is not None and p_colab.choice.gpu == "b200" and p_colab.choice.provider_id == "B200"
    assert p_colab.choice.pricing == "unknown" and p_colab.choice.cost is None

    p_kaggle = router.plan(conn, cfg, router.Request(vram_gb=20, hours=0.1, gpu="l4", backend="kaggle"))
    assert p_kaggle.choice is not None and p_kaggle.choice.gpu == "l4" and p_kaggle.choice.provider_id == "NvidiaL4"

    # Modal unknown pricing blocks without --allow-spend, succeeds with --allow-spend
    p_modal_blocked = router.plan(conn, cfg, router.Request(vram_gb=120, hours=0.1, gpu="b200", backend="modal"))
    assert p_modal_blocked.choice is None
    assert any(d["category"] == "unknown_pricing" for d in p_modal_blocked.details)
    p_modal_ok = router.plan(conn, cfg, router.Request(vram_gb=120, hours=0.1, gpu="b200", backend="modal", allow_spend=True))
    assert p_modal_ok.choice is not None and p_modal_ok.choice.provider_id == "B200" and p_modal_ok.choice.pricing == "unknown"


def test_stale_observations_expire(cfg, conn):
    """Issue #4: expired observations are reported as stale and no longer restrict routing."""
    from gpupool.backends import colab
    now = time.time()
    old = now - 200_000
    acct = colab.account_id(cfg)
    ledger.record_observation(conn, "colab", acct, "a100", "A100-40|40", vram_gb=40.0, observed_at=old)
    p = router.plan(conn, cfg, router.Request(vram_gb=41, hours=0.1, gpu="a100", backend="colab"), now=now)
    assert p.choice is not None and p.choice.freshness == "stale"
    assert "stale" in p.choice.evidence

    ledger.record_observation(conn, "colab", acct, "h100", "account_restriction",
                              eligible="no", reason="old error", observed_at=old)
    p2 = router.plan(conn, cfg, router.Request(vram_gb=40, hours=0.1, gpu="h100", backend="colab"), now=now)
    assert p2.choice is not None and p2.choice.gpu == "h100"


def test_runner_preflight_blocks_user_code_on_insufficient_vram(tmp_path):
    """Issue #4: no workload starts when allocated device has less VRAM than requested."""
    work = tmp_path / "work"
    work.mkdir()
    marker = tmp_path / "user_ran.txt"
    (work / "job.py").write_text(f"open({str(marker)!r}, 'w').write('RAN')\n")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text("#!/bin/sh\necho 'NVIDIA A100-SXM4-40GB, 40960, 40448'\n")
    fake_smi.chmod(0o755)

    source = common.runner_source(str(tmp_path / "src"), str(tmp_path / "out"), "job.py", [], [],
                                  bundle_b64=common.encode(common.make_bundle(work)),
                                  exit_with_code=False, min_vram_gb=41.0)
    runner = tmp_path / "runner.py"
    runner.write_text(source)
    import os
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")
    proc = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True, env=env)
    assert not marker.exists()
    dev, insuff = common.parse_device_probe(proc.stdout)
    assert dev["name"] == "NVIDIA A100-SXM4-40GB" and dev["total_gb"] == 40.0
    assert insuff is not None and insuff["required_gb"] == 41.0


def test_kaggle_budget_runs_out(cfg, conn):
    cfg["spark"]["enabled"] = False
    ledger.adjust(conn, "kaggle", 29.5)
    result = router.plan(conn, cfg, router.Request(vram_gb=8, hours=2))
    assert result.choice.backend == "colab"


def test_long_job_skips_session_capped_backends(cfg, conn):
    cfg["spark"]["enabled"] = False
    result = router.plan(conn, cfg, router.Request(vram_gb=8, hours=20))
    assert result.choice is None or result.choice.backend == "modal"


def test_modal_refuses_to_spend_past_credit(cfg, conn):
    req = router.Request(gpu="h100", hours=10, backend="modal")
    assert router.plan(conn, cfg, req).choice is None       # 10h * 3.95 > 30
    req.allow_spend = True
    assert "PAID" in router.plan(conn, cfg, req).choice.unit


def test_running_jobs_hold_budget(cfg, conn):
    ledger.add_job(conn, "j1", "kaggle", "t4", "a.py", 25)
    left = router.remaining(conn, cfg, "kaggle")
    assert left == pytest.approx(5)


def test_finish_charges_wall_clock(conn):
    ledger.add_job(conn, "j1", "colab", "a100", "a.py", 1)
    conn.execute("UPDATE jobs SET started_at = ? WHERE id = 'j1'", (time.time() - 1800,))
    ledger.finish_job(conn, "j1", "done", rate=10.0)
    assert ledger.get_job(conn, "j1")["cost"] == pytest.approx(5, abs=0.05)
    assert ledger.spent(conn, "colab", "month") == pytest.approx(5, abs=0.05)


def test_bundle_skips_git_and_outputs(tmp_path):
    (tmp_path / "train.py").write_text("print(1)")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("x")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "big.bin").write_text("x")
    data = common.make_bundle(tmp_path)
    names = tarfile.open(fileobj=io.BytesIO(data)).getnames()
    assert names == ["train.py"]


def test_runner_runs_script_and_writes_outputs(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "job.py").write_text(
        "import os, sys\n"
        "open(os.path.join(os.environ['GPUPOOL_OUTPUT_DIR'], 'r.txt'), 'w').write(sys.argv[1])\n")
    source = common.runner_source(str(tmp_path / "src"), str(tmp_path / "out"), "job.py", ["hi"], [],
                                  bundle_b64=common.encode(common.make_bundle(work)), remove_src=True)
    runner = tmp_path / "runner.py"
    runner.write_text(source)
    proc = subprocess.run([sys.executable, str(runner)])
    assert proc.returncode == 0
    assert (tmp_path / "out" / "r.txt").read_text() == "hi"
    assert not (tmp_path / "src").exists()


def test_runner_reports_failure_code(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "job.py").write_text("raise SystemExit(3)\n")
    source = common.runner_source(str(tmp_path / "src"), str(tmp_path / "out"), "job.py", [], [],
                                  bundle_b64=common.encode(common.make_bundle(work)),
                                  exit_with_code=False)
    out = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True).stdout
    assert "GPUPOOL_EXIT=3" in out


def test_kaggle_metadata_slug_matches_title(cfg):
    cfg["kaggle"]["username"] = "alice"
    meta = kaggle.metadata(cfg, "gp1213110000")
    assert meta["id"] == "alice/" + meta["title"]
    assert meta["enable_gpu"] is True


def test_kaggle_status_parsing():
    assert kaggle.parse_status('alice/x has status "KernelWorkerStatus.COMPLETE"') == "done"
    assert kaggle.parse_status('alice/x has status "KernelWorkerStatus.ERROR"') == "failed"
    assert kaggle.parse_status('alice/x has status "KernelWorkerStatus.RUNNING"') == "running"


def test_spark_run_script_records_exit_code(tmp_path):
    (tmp_path / "job.py").write_text("import sys; sys.exit(4)\n")
    (tmp_path / "run.sh").write_text(spark.run_script(sys.executable, "job.py", [], []))
    subprocess.run(["bash", str(tmp_path / "run.sh")])
    assert (tmp_path / "exit_code").read_text().strip() == "4"
    assert (tmp_path / "outputs").is_dir()


def test_command_timeout_is_an_error():
    with pytest.raises(common.BackendError, match="timed out"):
        common.run(["sleep", "5"], timeout=0.5)


def test_missing_command_is_an_error():
    with pytest.raises(common.BackendError, match="not found"):
        common.run(["no-such-gpupool-command"])


def test_driver_from_before_a_reboot_is_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    folder = common.job_dir("j1")
    import os
    (folder / "driver.pid").write_text(f"{os.getpid()} some-older-boot")
    assert common.driver_status("j1") == "lost"
    (folder / "driver.pid").write_text(f"{os.getpid()} {common.boot_id()}")
    assert common.driver_status("j1") == "running"


def test_ledger_backup_keeps_one_per_day(tmp_path, conn):
    first = ledger.backup(conn, tmp_path / "b")
    assert first and first.exists()
    assert ledger.backup(conn, tmp_path / "b") is None


def test_streaming_runner_passes_output_and_exit_code(tmp_path):
    """Inside Colab the runner must print the script's output itself."""
    bundle = tmp_path / "bundle.tar.gz"
    work = tmp_path / "work"
    work.mkdir()
    (work / "job.py").write_text("import sys\nprint('hello from job')\nsys.exit(3)\n")
    bundle.write_bytes(common.make_bundle(work))
    source = common.runner_source(str(tmp_path / "src"), str(tmp_path / "out"), "job.py", [], [],
                                  bundle_path=str(bundle), exit_with_code=False, stream_output=True)
    runner = tmp_path / "runner.py"
    runner.write_text(source)
    out = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True).stdout
    assert "hello from job" in out
    assert "GPUPOOL_EXIT=3" in out


def test_unknown_boot_id_trusts_the_pid(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    monkeypatch.setattr(common, "boot_id", lambda: None)
    (common.job_dir("j2") / "driver.pid").write_text(f"{os.getpid()} some-boot")
    assert common.driver_status("j2") == "running"
    assert common.driver_status("never-started") == "missing"


def test_kaggle_missing_kernel(monkeypatch):
    def refuse(cmd, **kw):
        raise common.BackendError("Cannot access kernel 'x/gpupool-1' (Permission 'kernels.get' was denied)")
    monkeypatch.setattr(kaggle, "run", refuse)
    assert kaggle.status({}, {"remote_ref": "x/gpupool-1"}) == "missing"


def test_driver_outcome_separates_refusal_from_exit_75(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    # Raw exit code 75 without a refusal outcome must be treated as failed, not refused.
    (common.job_dir("j3") / "driver.exit").write_text("75\n")
    assert common.driver_status("j3") == "failed"

    common.save_outcome("j4", {"kind": "refused", "phase": "allocate", "reason": "503"})
    (common.job_dir("j4") / "driver.exit").write_text("1\n")
    assert common.driver_status("j4") == "refused"


def test_spark_shell_path_preserves_tilde_and_quotes():
    assert spark.shell_path("~/gpupool-jobs/gp1") == '"$HOME"/gpupool-jobs/gp1'
    assert spark.shell_path("~/my jobs/a;rm") == '"$HOME"/\'my jobs/a;rm\''
    assert spark.shell_path("/opt/a b") == "'/opt/a b'"


def test_spark_memory_probe_modes(cfg, monkeypatch):
    # auto with discrete GPU VRAM
    monkeypatch.setattr(spark, "ssh", lambda c, cmd, **kw: "24576\n__GPUPOOL_MEM__\n65536\n")
    assert spark.probe_memory_gb(cfg) == pytest.approx(24.0)

    # auto with unified-memory [N/A] falls back to free -m
    monkeypatch.setattr(spark, "ssh", lambda c, cmd, **kw: "[N/A]\n__GPUPOOL_MEM__\n98304\n")
    assert spark.probe_memory_gb(cfg) == pytest.approx(96.0)

    # explicit vram mode fails on [N/A]
    cfg["spark"]["memory_mode"] = "vram"
    monkeypatch.setattr(spark, "ssh", lambda c, cmd, **kw: "[N/A]\n")
    with pytest.raises(ValueError):
        spark.probe_memory_gb(cfg)

    # explicit unified mode reads free -m
    cfg["spark"]["memory_mode"] = "unified"
    monkeypatch.setattr(spark, "ssh", lambda c, cmd, **kw: "32768\n")
    assert spark.probe_memory_gb(cfg) == pytest.approx(32.0)


def test_modal_lost_driver_checks_remote_exit_status(cfg, tmp_path, monkeypatch):
    from gpupool.backends import modal_backend
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    monkeypatch.setattr(modal_backend, "driver_status", lambda jid: "lost")
    job = {"id": "jm1", "remote_ref": "gpupool-jm1"}

    # Still running on Modal
    monkeypatch.setattr(modal_backend, "run", lambda cmd, **kw: "gpupool-jm1  ephemeral (detached)\n")
    assert modal_backend.status(cfg, job) == "running"

    # Stopped with exit code 0 -> done
    def fake_run_ok(cmd, **kw):
        if cmd[:3] == ["modal", "app", "list"]:
            return "gpupool-jm1  stopped\n"
        if cmd[:3] == ["modal", "volume", "get"]:
            from pathlib import Path
            Path(cmd[-1]).write_text("0")
            return ""
        return ""
    monkeypatch.setattr(modal_backend, "run", fake_run_ok)
    assert modal_backend.status(cfg, job) == "done"

    # Stopped with non-zero exit code -> failed (never false positive)
    def fake_run_fail(cmd, **kw):
        if cmd[:3] == ["modal", "app", "list"]:
            return "gpupool-jm1  stopped\n"
        if cmd[:3] == ["modal", "volume", "get"]:
            from pathlib import Path
            Path(cmd[-1]).write_text("1")
            return ""
        return ""
    monkeypatch.setattr(modal_backend, "run", fake_run_fail)
    assert modal_backend.status(cfg, job) == "failed"

    # Stopped with missing marker -> failed
    def fake_run_missing(cmd, **kw):
        if cmd[:3] == ["modal", "app", "list"]:
            return "gpupool-jm1  stopped\n"
        raise common.BackendError("not found")
    monkeypatch.setattr(modal_backend, "run", fake_run_missing)
    assert modal_backend.status(cfg, job) == "failed"


def test_doctor_skips_disabled_backends(cfg, monkeypatch, capsys):
    from gpupool import cli
    for name in ("spark", "kaggle", "colab", "modal"):
        cfg[name]["enabled"] = False
    monkeypatch.setattr(cli.shutil, "which", lambda tool: None)
    args = cli.build_parser().parse_args(["--json", "doctor"])
    rc = cli.cmd_doctor(args, cfg)
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {}
