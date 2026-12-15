import time

import pytest

from gpupool.backends import colab, kaggle, modal_backend, spark


@pytest.fixture(autouse=True)
def offline_discovery(monkeypatch):
    """Tests never ssh to a real Spark or shell out to real provider CLIs.

    Returns a mutable dict controlling mock Spark memory and default provider
    balances so individual tests can override any reading directly.
    """
    state = {
        "gb": 120.0,
        "total": 120.0,
        "error": None,
        "kaggle_remaining": 30.0,
        "kaggle_total": 30.0,
        "colab_remaining": 200.0,
        "modal_remaining": 30.0,
        "modal_used": 0.0,
        "modal_billed": 0.0,
    }
    spark.forget_memory()
    colab.clear_discovery_cache()
    kaggle.clear_discovery_cache()
    modal_backend.clear_discovery_cache()

    def fake_available_gb(cfg):
        if state["error"]:
            raise spark.BackendError(state["error"])
        return state["gb"]

    def fake_spark_discover(cfg):
        if state["error"]:
            return {"backend": "spark", "account": spark.account_id(cfg), "source": "ssh_probe",
                    "freshness": "live", "observed_at": time.time(), "gpus": [],
                    "error": state["error"], "error_kind": "unreachable"}
        return {"backend": "spark", "account": spark.account_id(cfg), "source": "ssh_probe",
                "freshness": "live", "observed_at": time.time(),
                "gpus": [{"name": "gb10", "provider_id": "NVIDIA GB10",
                          "vram_gb": state["total"], "vram_free_gb": state["gb"],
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

    def fake_colab_balance(cfg, force=False, now=None):
        rem = state["colab_remaining"]
        return {
            "backend": "colab", "account": colab.account_id(cfg), "source": "colab usage",
            "unit": "units", "status": "zero" if rem <= 0 else "known",
            "supports": {"balance": True, "usage": False, "reset": False, "expiration": False},
            "remaining": rem, "used": None, "total": None, "billed_cost": None,
            "usage_rate_per_hour": 0.0, "active_assignments": 0,
            "resets_at": None, "expires_at": None,
            "observed_at": now or time.time(), "freshness": "live", "error": None,
        }

    def fake_kaggle_discover(cfg):
        rates = cfg.get("kaggle", {}).get("rate", {})
        gpus = [{"name": "t4", "provider_id": "NvidiaTeslaT4", "vram_gb": None, "vram_free_gb": None,
                 "vram_source": "unknown", "rate": rates.get("t4"), "eligible": "unknown",
                 "evidence": "kaggle kernels push --help mentions NvidiaTeslaT4; VRAM unverified"}]
        return {"backend": "kaggle", "account": kaggle.account_id(cfg), "source": "cli_help",
                "freshness": "live", "observed_at": time.time(), "gpus": gpus,
                "error": None, "error_kind": None}

    def fake_kaggle_balance(cfg, force=False, now=None):
        rem = state["kaggle_remaining"]
        tot = state["kaggle_total"]
        return {
            "backend": "kaggle", "account": kaggle.account_id(cfg), "source": "kaggle quota",
            "unit": "hours", "status": "zero" if rem <= 0 else "known",
            "supports": {"balance": True, "usage": True, "reset": True, "expiration": False},
            "remaining": rem, "used": max(tot - rem, 0.0), "total": tot, "billed_cost": None,
            "resets_at": "2099-01-01T00:00:00+00:00", "expires_at": None,
            "observed_at": now or time.time(), "freshness": "live", "error": None,
        }

    def fake_modal_live_rates(cfg, force=False, now=None):
        return {
            "t4": ("T4", 0.59), "l4": ("L4", 0.80), "a10": ("A10", 1.10),
            "l40s": ("L40S", 1.95), "a100": ("A100-80GB", 2.50), "h100": ("H100", 3.95),
        }, "live"

    def fake_modal_balance(cfg, force=False, now=None):
        rem = state["modal_remaining"]
        return {
            "backend": "modal", "account": modal_backend.account_id(cfg),
            "source": "modal billing summary", "unit": "dollars",
            "status": "unsupported" if rem is None else ("zero" if rem <= 0 else "known"),
            "supports": {"balance": rem is not None, "usage": True, "reset": False, "expiration": True},
            "remaining": rem, "used": state["modal_used"], "total": None,
            "billed_cost": state["modal_billed"], "credits_applied": state["modal_used"],
            "expired": False, "resets_at": None, "expires_at": None,
            "observed_at": now or time.time(), "freshness": "live", "error": None,
        }

    monkeypatch.setattr(spark, "available_gb", fake_available_gb)
    monkeypatch.setattr(spark, "discover", fake_spark_discover)
    monkeypatch.setattr(colab, "discover", fake_colab_discover)
    monkeypatch.setattr(colab, "balance", fake_colab_balance)
    monkeypatch.setattr(kaggle, "discover", fake_kaggle_discover)
    monkeypatch.setattr(kaggle, "balance", fake_kaggle_balance)
    monkeypatch.setattr(modal_backend, "live_rates", fake_modal_live_rates)
    monkeypatch.setattr(modal_backend, "balance", fake_modal_balance)
    return state


@pytest.fixture
def spark_memory(offline_discovery):
    return offline_discovery
