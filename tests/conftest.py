import time

import pytest

from gpupool.backends import colab, kaggle, spark


@pytest.fixture(autouse=True)
def offline_discovery(monkeypatch):
    """Tests never ssh to a real Spark or shell out to real colab/kaggle CLIs.

    Set free["gb"] to change what Spark reports, or free["error"] to make it
    unreachable. Tests exercising real discovery parsing can monkeypatch
    discover or run directly.
    """
    free = {"gb": 120.0, "total": 120.0, "error": None}
    spark.forget_memory()
    colab.clear_discovery_cache()
    kaggle.clear_discovery_cache()

    def fake_available_gb(cfg):
        if free["error"]:
            raise spark.BackendError(free["error"])
        return free["gb"]

    def fake_spark_discover(cfg):
        if free["error"]:
            return {"backend": "spark", "account": spark.account_id(cfg), "source": "ssh_probe",
                    "freshness": "live", "observed_at": time.time(), "gpus": [],
                    "error": free["error"], "error_kind": "unreachable"}
        return {"backend": "spark", "account": spark.account_id(cfg), "source": "ssh_probe",
                "freshness": "live", "observed_at": time.time(),
                "gpus": [{"name": "gb10", "provider_id": "NVIDIA GB10",
                          "vram_gb": free["total"], "vram_free_gb": free["gb"],
                          "vram_source": "live", "rate": 0.0, "eligible": "yes",
                          "evidence": "ssh live probe (live_unified): NVIDIA GB10"}],
                "error": None, "error_kind": None}

    def fake_colab_discover(cfg):
        rates = cfg.get("colab", {}).get("rate", {})
        gpus = [
            {"name": tok.lower(), "provider_id": tok, "vram_gb": None, "vram_free_gb": None,
             "vram_source": "unknown", "rate": rates.get(tok.lower()), "eligible": "unknown",
             "evidence": f"colab new --help advertises {tok}; VRAM unverified"}
            for tok in ("T4", "L4", "G4", "A100", "H100")
        ]
        return {"backend": "colab", "account": colab.account_id(cfg), "source": "cli_help",
                "freshness": "live", "observed_at": time.time(), "gpus": gpus,
                "error": None, "error_kind": None}

    def fake_kaggle_discover(cfg):
        rates = cfg.get("kaggle", {}).get("rate", {})
        gpus = [{"name": "t4", "provider_id": "NvidiaTeslaT4", "vram_gb": None, "vram_free_gb": None,
                 "vram_source": "unknown", "rate": rates.get("t4"), "eligible": "unknown",
                 "evidence": "kaggle kernels push --help mentions NvidiaTeslaT4; VRAM unverified"}]
        return {"backend": "kaggle", "account": kaggle.account_id(cfg), "source": "cli_help",
                "freshness": "live", "observed_at": time.time(), "gpus": gpus,
                "error": None, "error_kind": None}

    monkeypatch.setattr(spark, "available_gb", fake_available_gb)
    monkeypatch.setattr(spark, "discover", fake_spark_discover)
    monkeypatch.setattr(colab, "discover", fake_colab_discover)
    monkeypatch.setattr(kaggle, "discover", fake_kaggle_discover)
    return free


@pytest.fixture
def spark_memory(offline_discovery):
    return offline_discovery
