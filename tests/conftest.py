import pytest

from gpupool.backends import spark


@pytest.fixture(autouse=True)
def spark_memory(monkeypatch):
    """Tests never ssh to a real Spark. Set free["gb"] to change what it reports,
    or free["error"] to make it unreachable."""
    free = {"gb": 120.0, "error": None}

    def fake_available_gb(cfg):
        if free["error"]:
            raise spark.BackendError(free["error"])
        return free["gb"]

    monkeypatch.setattr(spark, "available_gb", fake_available_gb)
    return free
