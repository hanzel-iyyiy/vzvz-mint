"""
Tests for WalletManager (Phase 2)
Run with: python -m pytest tests/test_wallet_manager.py -s
"""

import pytest
import os
from unittest.mock import MagicMock
from web3 import Web3
from eth_account import Account

from scripts.wallet_manager import WalletManager, WalletConfig


# ============================================================
# Helper: generate test keys
# ============================================================

def _generate_test_keys(n):
    """Generate n valid private keys for testing."""
    import secrets
    keys = []
    for _ in range(n):
        pk = "0x" + secrets.token_hex(32)
        keys.append(pk)
    return keys


# ============================================================
# WalletConfig defaults
# ============================================================

def test_wallet_config_defaults():
    config = WalletConfig()
    assert config.max_wallets == 5
    assert config.require_env is True


# ============================================================
# No PRIVATE_KEYS env
# ============================================================

def test_no_private_keys_raises_when_required(monkeypatch):
    monkeypatch.delenv("PRIVATE_KEYS", raising=False)
    with pytest.raises(ValueError, match="PRIVATE_KEYS not found"):
        WalletManager(WalletConfig(require_env=True))


def test_no_private_keys_silent_when_not_required(monkeypatch):
    monkeypatch.delenv("PRIVATE_KEYS", raising=False)
    wm = WalletManager(WalletConfig(require_env=False))
    assert wm.get_wallet_count() == 0
    assert wm.wallets == []
    assert wm.addresses == []


# ============================================================
# Load wallets from env
# ============================================================

def test_load_single_wallet(monkeypatch):
    keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", keys[0])
    wm = WalletManager(WalletConfig(require_env=True))
    assert wm.get_wallet_count() == 1
    assert wm.addresses[0] == Account.from_key(keys[0]).address


def test_load_multiple_wallets(monkeypatch):
    keys = _generate_test_keys(3)
    monkeypatch.setenv("PRIVATE_KEYS", ",".join(keys))
    wm = WalletManager(WalletConfig(require_env=True))
    assert wm.get_wallet_count() == 3


def test_max_wallets_limit_enforced(monkeypatch):
    keys = _generate_test_keys(7)
    monkeypatch.setenv("PRIVATE_KEYS", ",".join(keys))
    wm = WalletManager(WalletConfig(max_wallets=5))
    assert wm.get_wallet_count() == 5


# ============================================================
# Dedup (Phase 2 fix)
# ============================================================

def test_duplicate_keys_deduplicated(monkeypatch):
    """Same key twice should only load once."""
    keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", f"{keys[0]},{keys[0]}")
    wm = WalletManager(WalletConfig(require_env=True))
    assert wm.get_wallet_count() == 1


def test_duplicate_address_deduplicated(monkeypatch):
    """Two different keys producing same address (impossible in practice,
    but test the dedup logic) — use same key twice with different formatting."""
    keys = _generate_test_keys(1)
    # Same key, one with 0x prefix, one without (both valid)
    key_no_prefix = keys[0][2:]  # strip 0x
    monkeypatch.setenv("PRIVATE_KEYS", f"{keys[0]},0x{key_no_prefix}")
    wm = WalletManager(WalletConfig(require_env=True))
    assert wm.get_wallet_count() == 1  # dedup catches it


def test_mixed_duplicate_and_unique(monkeypatch):
    keys = _generate_test_keys(3)
    # keys[0] duplicated, keys[1] and keys[2] unique
    monkeypatch.setenv("PRIVATE_KEYS", f"{keys[0]},{keys[1]},{keys[0]},{keys[2]}")
    wm = WalletManager(WalletConfig(require_env=True))
    assert wm.get_wallet_count() == 3  # dedup removes one


# ============================================================
# Invalid keys
# ============================================================

def test_invalid_key_skipped(monkeypatch):
    valid_keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", f"{valid_keys[0]},0xinvalidkey")
    wm = WalletManager(WalletConfig(require_env=True))
    assert wm.get_wallet_count() == 1  # only valid key loaded


def test_all_invalid_keys_raises(monkeypatch):
    monkeypatch.setenv("PRIVATE_KEYS", "0xinvalid1,0xinvalid2")
    with pytest.raises(ValueError, match="No valid wallets"):
        WalletManager(WalletConfig(require_env=True))


# ============================================================
# get_account
# ============================================================

def test_get_account_by_index(monkeypatch):
    keys = _generate_test_keys(2)
    monkeypatch.setenv("PRIVATE_KEYS", ",".join(keys))
    wm = WalletManager(WalletConfig(require_env=True))
    acc0 = wm.get_account(0)
    acc1 = wm.get_account(1)
    assert acc0.address == Account.from_key(keys[0]).address
    assert acc1.address == Account.from_key(keys[1]).address


def test_get_account_out_of_range(monkeypatch):
    keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", keys[0])
    wm = WalletManager(WalletConfig(require_env=True))
    with pytest.raises(IndexError, match="out of range"):
        wm.get_account(5)


# ============================================================
# get_nonce
# ============================================================

def test_get_nonce_pending(monkeypatch):
    keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", keys[0])
    wm = WalletManager(WalletConfig(require_env=True))
    
    w3 = MagicMock()
    w3.eth.get_transaction_count.return_value = 42
    addr = wm.addresses[0]
    nonce = wm.get_nonce(w3, addr)
    assert nonce == 42
    # Verify it used "pending" tag
    w3.eth.get_transaction_count.assert_called_with(addr, "pending")


def test_get_nonce_fallback_to_latest(monkeypatch):
    keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", keys[0])
    wm = WalletManager(WalletConfig(require_env=True))
    
    w3 = MagicMock()
    # First call (pending) fails, second call (latest) succeeds
    w3.eth.get_transaction_count.side_effect = [ConnectionError("timeout"), 42]
    addr = wm.addresses[0]
    nonce = wm.get_nonce(w3, addr)
    assert nonce == 42


# ============================================================
# wallets property returns copy
# ============================================================

def test_wallets_returns_copy(monkeypatch):
    keys = _generate_test_keys(1)
    monkeypatch.setenv("PRIVATE_KEYS", keys[0])
    wm = WalletManager(WalletConfig(require_env=True))
    wallets1 = wm.wallets
    wallets2 = wm.wallets
    assert wallets1 == wallets2
    assert wallets1 is not wallets2  # different list objects


# ============================================================
# summary
# ============================================================

def test_summary_includes_count_and_addresses(monkeypatch):
    keys = _generate_test_keys(2)
    monkeypatch.setenv("PRIVATE_KEYS", ",".join(keys))
    wm = WalletManager(WalletConfig(require_env=True))
    summary = wm.summary()
    assert "2 wallet" in summary
    for addr in wm.addresses:
        assert addr in summary


def test_negative_wallet_index_rejected(monkeypatch):
    """A negative index used to sail past the `index >= len` check and return a
    different wallet via Python's wrap-around indexing."""
    keys = _generate_test_keys(2)
    monkeypatch.setenv("PRIVATE_KEYS", ",".join(keys))
    wm = WalletManager()

    with pytest.raises(IndexError):
        wm.get_account(-1)
