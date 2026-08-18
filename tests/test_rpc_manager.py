"""
Tests for RPCManager (Phase 2)
Run with: python -m pytest tests/test_rpc_manager.py -s
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from web3 import Web3

from scripts.rpc_manager import RPCManager, RPCConfig


# ============================================================
# RPCConfig defaults
# ============================================================

def test_rpc_config_defaults():
    config = RPCConfig()
    assert config.failure_threshold == 3
    assert config.recovery_cooldown == 30
    assert config.health_check_timeout == 5
    assert config.request_timeout == 20


def test_rpc_config_custom():
    config = RPCConfig(
        failure_threshold=5,
        recovery_cooldown=60,
        health_check_timeout=10,
        request_timeout=30,
    )
    assert config.failure_threshold == 5
    assert config.recovery_cooldown == 60
    assert config.health_check_timeout == 10
    assert config.request_timeout == 30


def test_no_dead_max_failures_field():
    """max_failures was removed in Phase 2 fix — ensure it's gone."""
    config = RPCConfig()
    assert not hasattr(config, "max_failures")


# ============================================================
# Default RPCs
# ============================================================

def test_default_rpcs_loaded():
    """When no rpc_urls provided, should use safe public defaults."""
    manager = RPCManager()
    assert "eth" in manager.config.rpc_urls
    assert "base" in manager.config.rpc_urls
    assert "arbitrum" in manager.config.rpc_urls


def test_custom_rpcs_loaded():
    config = RPCConfig(
        rpc_urls={"eth": ["https://my-eth-rpc.example.com"]},
    )
    manager = RPCManager(config)
    assert "eth" in manager.config.rpc_urls
    assert manager.config.rpc_urls["eth"] == ["https://my-eth-rpc.example.com"]


# ============================================================
# get_web3 — no RPC for chain
# ============================================================

def test_get_web3_unknown_chain_raises():
    manager = RPCManager(RPCConfig(rpc_urls={"eth": ["https://example.com"]}))
    with pytest.raises(ValueError, match="No RPC configured"):
        manager.get_web3("nonexistent")


# ============================================================
# Circuit breaker — failure tracking
# ============================================================

def test_record_failure_increments_count():
    manager = RPCManager(RPCConfig(rpc_urls={"eth": ["https://example.com"]}))
    manager._record_failure("https://example.com")
    assert manager._states["https://example.com"]["failure_count"] == 1


def test_record_failure_triggers_cooldown_at_threshold():
    manager = RPCManager(RPCConfig(
        rpc_urls={"eth": ["https://example.com"]},
        failure_threshold=3,
        recovery_cooldown=30,
    ))
    for _ in range(3):
        manager._record_failure("https://example.com")
    state = manager._states["https://example.com"]
    assert state["failure_count"] >= 3
    assert state["cooldown_until"] > 0


def test_mark_failure_public_api():
    manager = RPCManager(RPCConfig(rpc_urls={"eth": ["https://example.com"]}))
    manager.mark_failure("https://example.com")
    assert manager._states["https://example.com"]["failure_count"] == 1


# ============================================================
# get_last_url — needed so SWITCH_RPC recovery can mark_failure()
# against the endpoint that actually failed (was previously always
# None since nothing tracked it)
# ============================================================

def test_get_last_url_none_before_any_request():
    manager = RPCManager(RPCConfig(rpc_urls={"eth": ["https://example.com"]}))
    assert manager.get_last_url("eth") is None


def test_get_last_url_tracks_selection(monkeypatch):
    manager = RPCManager(RPCConfig(rpc_urls={"eth": ["https://example.com"]}))
    monkeypatch.setattr(manager, "health_check", lambda url, chain=None: True)
    manager.get_web3("eth")
    assert manager.get_last_url("eth") == "https://example.com"


# ============================================================
# get_status
# ============================================================

def test_get_status_shape():
    manager = RPCManager(RPCConfig(rpc_urls={"eth": ["https://example.com"]}))
    manager._record_failure("https://example.com")
    status = manager.get_status()
    assert "rpc_status" in status
    assert "configured_chains" in status
    assert "https://example.com" in status["rpc_status"]
    assert status["rpc_status"]["https://example.com"]["failure_count"] == 1
    assert "in_cooldown" in status["rpc_status"]["https://example.com"]
    assert "cooldown_remaining_sec" in status["rpc_status"]["https://example.com"]


# ============================================================
# from_env
# ============================================================

def test_from_env_loads_chains(monkeypatch):
    monkeypatch.setenv("RPC_URL_ETH", "https://my-eth.example.com")
    monkeypatch.setenv("RPC_URL_BASE", "https://my-base.example.com")
    manager = RPCManager.from_env()
    assert "eth" in manager.config.rpc_urls
    assert manager.config.rpc_urls["eth"] == ["https://my-eth.example.com"]
    assert "base" in manager.config.rpc_urls


def test_from_env_comma_separated(monkeypatch):
    monkeypatch.setenv("RPC_URL_ETH", "https://primary.example.com,https://fallback.example.com")
    manager = RPCManager.from_env()
    assert len(manager.config.rpc_urls["eth"]) == 2
    assert manager.config.rpc_urls["eth"][0] == "https://primary.example.com"
    assert manager.config.rpc_urls["eth"][1] == "https://fallback.example.com"


def test_from_env_skips_placeholder(monkeypatch):
    """Values containing 'YOUR_' should be skipped (from .env.example template)."""
    monkeypatch.setenv("RPC_URL_ETH", "https://YOUR_ETH_RPC_HERE")
    manager = RPCManager.from_env()
    # Should fall back to defaults since the only value was a placeholder
    assert "eth" in manager.config.rpc_urls  # default fallback
    assert "https://YOUR_ETH_RPC_HERE" not in manager.config.rpc_urls.get("eth", [])


def test_from_env_empty_uses_defaults(monkeypatch):
    monkeypatch.delenv("RPC_URL_ETH", raising=False)
    monkeypatch.delenv("RPC_URL_BASE", raising=False)
    monkeypatch.delenv("RPC_URL_ARBITRUM", raising=False)
    manager = RPCManager.from_env()
    # Falls back to built-in defaults
    assert len(manager.config.rpc_urls) > 0
