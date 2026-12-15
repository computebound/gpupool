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


def test_big_memory_skips_kaggle(cfg, conn):
    ledger.add_job(conn, "j1", "spark", "gb10", "a.py", 5)
    result = router.plan(conn, cfg, router.Request(vram_gb=40, hours=2))
    assert result.choice.backend == "colab"
    assert result.choice.gpu == "a100"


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
    cfg["kaggle"]["username"] = "kedar"
    meta = kaggle.metadata(cfg, "gp1213110000")
    assert meta["id"] == "kedar/" + meta["title"]
    assert meta["enable_gpu"] is True


def test_kaggle_status_parsing():
    assert kaggle.parse_status('kedar/x has status "KernelWorkerStatus.COMPLETE"') == "done"
    assert kaggle.parse_status('kedar/x has status "KernelWorkerStatus.ERROR"') == "failed"
    assert kaggle.parse_status('kedar/x has status "KernelWorkerStatus.RUNNING"') == "running"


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


def test_driver_refused_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    (common.job_dir("j3") / "driver.exit").write_text(f"{common.EXIT_REFUSED}\n")
    assert common.driver_status("j3") == "refused"
