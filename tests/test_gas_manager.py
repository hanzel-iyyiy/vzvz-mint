"""
Tests for GasManager (Phase 2)
Run with: python -m pytest tests/test_gas_manager.py -s
"""

import pytest
from unittest.mock import MagicMock
from web3 import Web3
from web3.exceptions import ContractLogicError

from scripts.gas_manager import GasManager, GasConfig


# ============================================================
# Mock helpers
# ============================================================

def _mock_w3_with_base_fee(base_fee_wei):
    """Create a mock Web3 instance with a specific base fee."""
    w3 = MagicMock()
    block = {"baseFeePerGas": base_fee_wei}
    w3.eth.get_block.return_value = block
    w3.to_wei = Web3.to_wei
    w3.from_wei = Web3.from_wei
    return w3


def _mock_w3_legacy(gas_price_wei):
    """Create a mock Web3 instance for legacy gas pricing."""
    w3 = MagicMock()
    w3.eth.gas_price = gas_price_wei
    w3.to_wei = Web3.to_wei
    w3.from_wei = Web3.from_wei
    return w3


def _mock_w3_no_base_fee(gas_price_wei):
    """Mock where baseFeePerGas is None (non-EIP-1559 chain)."""
    w3 = MagicMock()
    block = {"baseFeePerGas": None}
    w3.eth.get_block.return_value = block
    w3.eth.gas_price = gas_price_wei
    w3.to_wei = Web3.to_wei
    w3.from_wei = Web3.from_wei
    return w3


def _mock_w3_estimate(estimated_gas):
    """Mock for gas estimation tests."""
    w3 = MagicMock()
    w3.eth.estimate_gas.return_value = estimated_gas
    return w3


# ============================================================
# GasConfig defaults
# ============================================================

def test_gas_config_defaults():
    config = GasConfig()
    assert config.gas_limit_buffer == 1.25
    assert config.max_gas_price_gwei == 120
    assert config.priority_fee_gwei == 2
    assert config.fallback_gas_price_gwei == 30


def test_gas_config_custom():
    config = GasConfig(
        gas_limit_buffer=1.5,
        max_gas_price_gwei=500,
        priority_fee_gwei=5,
        fallback_gas_price_gwei=50,
    )
    assert config.gas_limit_buffer == 1.5
    assert config.max_gas_price_gwei == 500
    assert config.priority_fee_gwei == 5
    assert config.fallback_gas_price_gwei == 50


# ============================================================
# EIP-1559 gas price
# ============================================================

def test_eip1559_returns_type_2():
    w3 = _mock_w3_with_base_fee(Web3.to_wei(20, "gwei"))
    gm = GasManager()
    result = gm.get_current_gas_price(w3, use_eip1559=True)
    assert result["type"] == 2
    assert "maxFeePerGas" in result
    assert "maxPriorityFeePerGas" in result


def test_eip1559_max_fee_calculation():
    base_fee = Web3.to_wei(20, "gwei")
    w3 = _mock_w3_with_base_fee(base_fee)
    gm = GasManager(GasConfig(priority_fee_gwei=2))
    result = gm.get_current_gas_price(w3, use_eip1559=True)
    # max_fee = (base_fee * 2) + priority — buffers base fee volatility
    # (up to 12.5%/block under congestion) rather than just the priority fee.
    expected_max = (base_fee * 2) + Web3.to_wei(2, "gwei")
    assert result["maxFeePerGas"] == expected_max


def test_eip1559_max_fee_survives_two_congested_blocks():
    """Regression: the old base_fee + priority*2 formula left maxFeePerGas too
    low to survive ~2 blocks of sustained 12.5% base fee increases — exactly
    the failure mode during a contested mint."""
    base_fee = Web3.to_wei(20, "gwei")
    w3 = _mock_w3_with_base_fee(base_fee)
    gm = GasManager(GasConfig(priority_fee_gwei=2, max_gas_price_gwei=1000))
    result = gm.get_current_gas_price(w3, use_eip1559=True)

    base_fee_after_two_blocks = int(base_fee * 1.125 * 1.125)
    assert result["maxFeePerGas"] >= base_fee_after_two_blocks


def test_eip1559_safety_cap_applied():
    """When calculated max_fee exceeds cap, it should be clamped."""
    base_fee = Web3.to_wei(200, "gwei")  # way above 120 gwei cap
    w3 = _mock_w3_with_base_fee(base_fee)
    gm = GasManager(GasConfig(max_gas_price_gwei=120, priority_fee_gwei=2))
    result = gm.get_current_gas_price(w3, use_eip1559=True)
    max_fee_gwei = Web3.from_wei(result["maxFeePerGas"], "gwei")
    assert max_fee_gwei <= 120


def test_eip1559_priority_clamped_to_max_fee():
    """Priority fee must never exceed maxFeePerGas."""
    base_fee = Web3.to_wei(1, "gwei")  # very low base fee
    w3 = _mock_w3_with_base_fee(base_fee)
    gm = GasManager(GasConfig(max_gas_price_gwei=120, priority_fee_gwei=200))
    result = gm.get_current_gas_price(w3, use_eip1559=True)
    assert result["maxPriorityFeePerGas"] <= result["maxFeePerGas"]


# ============================================================
# Legacy gas price fallback
# ============================================================

def test_legacy_gas_price():
    w3 = _mock_w3_legacy(Web3.to_wei(30, "gwei"))
    gm = GasManager()
    result = gm.get_current_gas_price(w3, use_eip1559=False)
    assert "gasPrice" in result
    assert result["gasPrice"] == Web3.to_wei(30, "gwei")
    # FIX B: a legacy tx must NOT carry a "type" key. eth_account routes any
    # dict containing "type" to TypedTransaction.from_dict, which raises
    # `TypeError: Unknown Transaction type: 0`. This test previously asserted
    # type == 0 — i.e. it locked in the bug.
    assert "type" not in result
    assert "maxFeePerGas" not in result


def test_legacy_safety_cap():
    w3 = _mock_w3_legacy(Web3.to_wei(500, "gwei"))  # above 120 cap
    gm = GasManager(GasConfig(max_gas_price_gwei=120))
    result = gm.get_current_gas_price(w3, use_eip1559=False)
    assert result["gasPrice"] == Web3.to_wei(120, "gwei")


# ============================================================
# baseFeePerGas missing → legacy fallback
# ============================================================

def test_base_fee_missing_falls_back_to_legacy():
    """When baseFeePerGas is None, should fall back to legacy pricing."""
    w3 = _mock_w3_no_base_fee(Web3.to_wei(25, "gwei"))
    gm = GasManager()
    result = gm.get_current_gas_price(w3, use_eip1559=True)
    assert "gasPrice" in result
    assert "type" not in result          # FIX B — see test_legacy_gas_price
    assert "maxFeePerGas" not in result


# ============================================================
# Gas estimation with buffer
# ============================================================

def test_estimate_gas_with_buffer():
    w3 = _mock_w3_estimate(100000)
    gm = GasManager(GasConfig(gas_limit_buffer=1.25))
    result = gm.estimate_gas_with_buffer(w3, {})
    assert result == 125000  # 100000 * 1.25


def test_estimate_gas_custom_buffer():
    w3 = _mock_w3_estimate(100000)
    gm = GasManager(GasConfig(gas_limit_buffer=1.5))
    result = gm.estimate_gas_with_buffer(w3, {}, buffer=2.0)
    assert result == 200000  # 100000 * 2.0


def test_estimate_gas_contract_logic_error_reraised():
    """ContractLogicError should be re-raised, not masked."""
    w3 = MagicMock()
    w3.eth.estimate_gas.side_effect = ContractLogicError("execution reverted: sold out")
    gm = GasManager()
    with pytest.raises(ContractLogicError):
        gm.estimate_gas_with_buffer(w3, {})


def test_estimate_gas_rpc_error_uses_fallback():
    """Non-ContractLogicError exceptions should use configurable fallback."""
    w3 = MagicMock()
    w3.eth.estimate_gas.side_effect = ConnectionError("RPC timeout")
    gm = GasManager()
    result = gm.estimate_gas_with_buffer(w3, {})
    assert result == 500_000  # BUG#6: updated from 300k to 500k default


# ============================================================
# from_env
# ============================================================

def test_from_env_with_valid_values(monkeypatch):
    monkeypatch.setenv("GAS_LIMIT_BUFFER", "1.5")
    monkeypatch.setenv("MAX_GAS_PRICE_GWEI", "500")
    monkeypatch.setenv("PRIORITY_FEE_GWEI", "5")
    monkeypatch.setenv("FALLBACK_GAS_PRICE_GWEI", "50")
    gm = GasManager.from_env()
    assert gm.config.gas_limit_buffer == 1.5
    assert gm.config.max_gas_price_gwei == 500
    assert gm.config.priority_fee_gwei == 5
    assert gm.config.fallback_gas_price_gwei == 50


def test_from_env_with_invalid_values_falls_back(monkeypatch):
    monkeypatch.setenv("GAS_LIMIT_BUFFER", "not_a_number")
    monkeypatch.setenv("MAX_GAS_PRICE_GWEI", "also_not")
    monkeypatch.setenv("PRIORITY_FEE_GWEI", "")
    monkeypatch.setenv("FALLBACK_GAS_PRICE_GWEI", "")
    gm = GasManager.from_env()
    assert gm.config.gas_limit_buffer == 1.25
    assert gm.config.max_gas_price_gwei == 120
    assert gm.config.priority_fee_gwei == 2
    assert gm.config.fallback_gas_price_gwei == 30
