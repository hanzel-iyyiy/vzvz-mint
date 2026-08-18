"""
Tests for MintExecutor + RecoveryExecutor (Phase 3)
Run with: python -m pytest tests/test_mint_executor.py -s
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from web3 import Web3
from web3.exceptions import ContractLogicError, TimeExhausted, TransactionNotFound
from eth_account import Account

from scripts.error_analyzer import ErrorAnalyzer, ErrorCategory, RecoveryAction, AnalyzedError
from scripts.gas_manager import GasManager, GasConfig
from scripts.rpc_manager import RPCManager, RPCConfig
from scripts.wallet_manager import WalletManager, WalletConfig
from scripts.recovery_executor import RecoveryExecutor
from scripts.mint_executor import MintExecutor, MintResult


# ============================================================
# Helpers
# ============================================================

def _mock_w3(block_number=100, base_fee_gwei=20, gas_estimate=100000, call_result="0x"):
    """Create a fully mocked Web3 instance for mint execution."""
    w3 = MagicMock()
    w3.eth.get_block.return_value = {"baseFeePerGas": Web3.to_wei(base_fee_gwei, "gwei")}
    w3.eth.estimate_gas.return_value = gas_estimate
    w3.eth.call.return_value = bytes.fromhex(call_result.replace("0x", ""))
    w3.eth.get_transaction_count.return_value = 5
    w3.eth.send_raw_transaction.return_value = bytes.fromhex("abcdef1234567890")
    w3.eth.wait_for_transaction_receipt.return_value = {
        "status": 1,
        "gasUsed": 80000,
        "transactionHash": bytes.fromhex("abcdef1234567890"),
    }
    w3.to_wei = Web3.to_wei
    w3.from_wei = Web3.from_wei
    w3.provider.endpoint_uri = "https://mock-rpc.example.com"
    return w3


# Publicly-known Hardhat test key. Never holds funds; safe to commit.
TEST_PRIVATE_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"


def _signing_wallet_manager(record_into=None):
    """WalletManager whose account is a REAL eth_account signer.

    The suite used to mock sign_transaction with a MagicMock, which accepts any
    dict at all — which is precisely why a tx carrying `type: 0` (rejected
    outright by eth_account) passed 82 tests. Signing for real means the tx dict
    this bot builds is validated on every single mint test.
    """
    account = Account.from_key(TEST_PRIVATE_KEY)
    if record_into is not None:
        inner = account.sign_transaction

        def _recording(tx):
            record_into.clear()
            record_into.update(tx)
            return inner(tx)          # still really signs, still really validates

        account.sign_transaction = _recording

    wallet_manager = MagicMock(spec=WalletManager)
    wallet_manager.get_account.return_value = account
    wallet_manager.get_nonce.return_value = 5
    return wallet_manager


def _build_executor(w3=None, wallet_manager=None):
    """Build a MintExecutor with mocked managers but a real signer."""
    gas_manager = GasManager(GasConfig())
    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = w3 or _mock_w3()

    if wallet_manager is None:
        wallet_manager = _signing_wallet_manager()
    
    error_analyzer = ErrorAnalyzer()
    recovery_executor = MagicMock(spec=RecoveryExecutor)
    recovery_executor.execute.return_value = {"executed": True, "action": "retry"}
    
    return MintExecutor(
        gas_manager=gas_manager,
        rpc_manager=rpc_manager,
        wallet_manager=wallet_manager,
        error_analyzer=error_analyzer,
        recovery_executor=recovery_executor,
    )


# ============================================================
# MintResult
# ============================================================

def test_mint_result_to_dict():
    result = MintResult(success=True, tx_hash="0xabc", gas_used=80000)
    d = result.to_dict()
    assert d["success"] is True
    assert d["tx_hash"] == "0xabc"
    assert d["gas_used"] == 80000


def test_mint_result_private_fields_excluded():
    result = MintResult(success=True, _internal="secret")
    d = result.to_dict()
    assert "_internal" not in d


# ============================================================
# Dry run
# ============================================================

def test_dry_run_success():
    w3 = _mock_w3(call_result="0x")
    executor = _build_executor(w3=w3)
    result = executor.dry_run_mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        value=0,
    )
    assert result["success"] is True
    assert result["mode"] == "dry_run"
    assert result["would_revert"] is False
    assert "gas_limit" in result
    assert "gas_price_info" in result


def test_dry_run_revert_detected():
    w3 = _mock_w3()
    w3.eth.call.side_effect = ContractLogicError("execution reverted: sold out")
    executor = _build_executor(w3=w3)
    result = executor.dry_run_mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
    )
    assert result["success"] is False
    assert result["would_revert"] is True
    assert "error" in result
    assert result["error"]["category"] == "sold_out"


def test_dry_run_with_gas_override():
    w3 = _mock_w3()
    executor = _build_executor(w3=w3)
    result = executor.dry_run_mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        gas_limit=500000,
        gas_price_overrides={"maxFeePerGas": Web3.to_wei(50, "gwei")},
    )
    assert result["success"] is True
    assert result["gas_limit"] == 500000


# ============================================================
# Live mint
# ============================================================

def test_live_mint_success():
    w3 = _mock_w3()
    executor = _build_executor(w3=w3)
    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        value=Web3.to_wei(0.01, "ether"),
    )
    assert result["success"] is True
    assert result["mode"] == "live"
    assert result["attempts"] == 1
    assert "tx_hash" in result
    assert result["gas_used"] == 80000


def test_live_mint_permanent_error_exits_early():
    """Sold out → should not retry, exit immediately."""
    w3 = _mock_w3()
    w3.eth.estimate_gas.side_effect = ContractLogicError("execution reverted: sold out")
    executor = _build_executor(w3=w3)
    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
    )
    assert result["success"] is False
    assert result["attempts"] == 1  # no retry
    assert result["error"]["category"] == "sold_out"


def test_live_mint_retryable_error_retries():
    """RPC timeout → should retry up to max_attempts."""
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.side_effect = TimeExhausted("timeout")
    executor = _build_executor(w3=w3)
    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
    )
    assert result["success"] is False
    assert result["attempts"] == 3  # retried 3 times
    assert result["error"]["category"] == "rpc_timeout"


def test_live_mint_succeeds_on_retry():
    """Fail first attempt, succeed on second."""
    w3 = _mock_w3()
    # First send fails with timeout, second succeeds
    w3.eth.send_raw_transaction.side_effect = [TimeExhausted("timeout"), bytes.fromhex("abcdef")]
    w3.eth.wait_for_transaction_receipt.return_value = {
        "status": 1,
        "gasUsed": 80000,
    }
    executor = _build_executor(w3=w3)
    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
    )
    assert result["success"] is True
    assert result["attempts"] == 2


def test_live_mint_no_wallet_manager_raises():
    """Without wallet_manager, mint should raise RuntimeError."""
    gas_manager = GasManager(GasConfig())
    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = _mock_w3()
    
    executor = MintExecutor(
        gas_manager=gas_manager,
        rpc_manager=rpc_manager,
        wallet_manager=None,
    )
    with pytest.raises(RuntimeError, match="WalletManager not loaded"):
        executor.mint(
            chain="eth",
            contract_address="0x" + "2" * 40,
            calldata="0xabcdef",
        )


# ============================================================
# RecoveryExecutor
# ============================================================

def test_recovery_skip_wallet():
    """SKIP_WALLET action should return skip_wallet=True."""
    rpc_manager = MagicMock(spec=RPCManager)
    recovery = RecoveryExecutor(rpc_manager)
    
    analyzed = AnalyzedError(
        category=ErrorCategory.INSUFFICIENT_FUNDS,
        original_exception=Exception("insufficient funds"),
        suggested_action=RecoveryAction.SKIP_WALLET,
        retryable=False,
        confidence=0.98,
        user_message="Insufficient funds",
    )
    result = recovery.execute(analyzed, {})
    assert result["skip_wallet"] is True
    assert result["executed"] is True


def test_recovery_refresh_nonce():
    """REFRESH_NONCE should call wallet_manager.get_nonce."""
    w3 = _mock_w3()
    wallet_manager = MagicMock(spec=WalletManager)
    wallet_manager.get_nonce.return_value = 10
    rpc_manager = MagicMock(spec=RPCManager)
    
    recovery = RecoveryExecutor(rpc_manager, wallet_manager)
    analyzed = AnalyzedError(
        category=ErrorCategory.NONCE_TOO_LOW,
        original_exception=Exception("nonce too low"),
        suggested_action=RecoveryAction.REFRESH_NONCE,
        retryable=True,
        confidence=0.98,
        wait_seconds=0.3,
    )
    result = recovery.execute(analyzed, {"address": "0x123", "w3": w3})
    assert result["executed"] is True
    assert result["new_nonce"] == 10


def test_recovery_switch_rpc():
    """SWITCH_RPC should mark failure and get new web3."""
    rpc_manager = MagicMock(spec=RPCManager)
    new_w3 = _mock_w3()
    rpc_manager.get_web3.return_value = new_w3
    
    recovery = RecoveryExecutor(rpc_manager)
    analyzed = AnalyzedError(
        category=ErrorCategory.NETWORK_DISCONNECT,
        original_exception=Exception("connection reset"),
        suggested_action=RecoveryAction.SWITCH_RPC,
        retryable=True,
        confidence=0.88,
        wait_seconds=3.0,
    )
    result = recovery.execute(analyzed, {"chain": "eth", "rpc_url": "https://old.example.com"})
    assert result["executed"] is True
    assert result["new_web3"] is new_w3
    rpc_manager.mark_failure.assert_called_once_with("https://old.example.com")


def test_recovery_increase_gas():
    """INCREASE_GAS should return increase_gas=True."""
    rpc_manager = MagicMock(spec=RPCManager)
    recovery = RecoveryExecutor(rpc_manager)
    
    analyzed = AnalyzedError(
        category=ErrorCategory.REPLACEMENT_UNDERPRICED,
        original_exception=Exception("replacement transaction underpriced"),
        suggested_action=RecoveryAction.INCREASE_GAS,
        retryable=True,
        confidence=0.95,
    )
    result = recovery.execute(analyzed, {})
    assert result["increase_gas"] is True
    assert result["executed"] is True


def test_recovery_error_handling():
    """RecoveryExecutor should catch exceptions and return error."""
    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.side_effect = ConnectionError("RPC down")
    
    recovery = RecoveryExecutor(rpc_manager)
    analyzed = AnalyzedError(
        category=ErrorCategory.NETWORK_DISCONNECT,
        original_exception=Exception("connection reset"),
        suggested_action=RecoveryAction.SWITCH_RPC,
        retryable=True,
        confidence=0.88,
        wait_seconds=0,
    )
    result = recovery.execute(analyzed, {"chain": "eth"})
    assert result["executed"] is False
    assert "error" in result


# ============================================================
# Regression tests: BUG#1 (INCREASE_GAS silently dropped) and
# BUG#2 (receipt-timeout double-broadcast with a new nonce)
# ============================================================

def _wallet_manager_fixed_nonce(nonce, address="0x" + "1" * 40):
    account = MagicMock()
    account.address = address
    sent_txs = []

    def _sign(tx):
        sent_txs.append(dict(tx))
        return MagicMock(raw_transaction=b"signed_tx")

    account.sign_transaction.side_effect = _sign

    wm = MagicMock(spec=WalletManager)
    wm.get_account.return_value = account
    wm.get_nonce.return_value = nonce
    return wm, sent_txs


def test_increase_gas_is_actually_applied_on_retry():
    """BUG#1 regression: a 'replacement transaction underpriced' rejection
    must raise gas price on the next attempt, not just log increase_gas and
    resend the identical price (which would just fail the same way again)."""
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.side_effect = [
        Exception("replacement transaction underpriced"),
        bytes.fromhex("abcdef1234567890"),
    ]

    wallet_manager, sent_txs = _wallet_manager_fixed_nonce(nonce=5)
    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = w3

    # Real ErrorAnalyzer + RecoveryExecutor (not mocked) so increase_gas
    # actually flows end to end into the next attempt's tx.
    executor = MintExecutor(
        gas_manager=GasManager(GasConfig()),
        rpc_manager=rpc_manager,
        wallet_manager=wallet_manager,
        error_analyzer=ErrorAnalyzer(),
        recovery_executor=RecoveryExecutor(rpc_manager, wallet_manager),
    )

    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
    )

    assert result["success"] is True
    assert result["attempts"] == 2
    assert len(sent_txs) == 2
    assert sent_txs[1]["maxFeePerGas"] > sent_txs[0]["maxFeePerGas"], (
        "gas was not bumped after an INCREASE_GAS recovery — attempt 2 "
        "would likely hit the same 'underpriced' rejection as attempt 1"
    )
    assert sent_txs[0]["nonce"] == sent_txs[1]["nonce"] == 5


def test_receipt_timeout_replaces_same_nonce_not_new_broadcast():
    """BUG#2 regression: if wait_for_transaction_receipt times out AFTER a tx
    was already broadcast, the next attempt must check that tx and, if still
    pending, replace it with the SAME nonce + higher gas — never fetch a new
    nonce and fire a second, independently-valid transaction."""
    w3 = _mock_w3()
    # Attempt 1's wait times out (tx already broadcast, just slow).
    # Attempt 2's replacement tx confirms normally.
    w3.eth.wait_for_transaction_receipt.side_effect = [
        TimeExhausted("timeout"),
        {"status": 1, "gasUsed": 80000, "transactionHash": bytes.fromhex("2222222222222222")},
    ]
    # First status check on attempt 2: original tx still pending.
    w3.eth.get_transaction_receipt.side_effect = [
        TransactionNotFound("still pending"),
    ]
    w3.eth.send_raw_transaction.side_effect = [
        bytes.fromhex("1111111111111111"),
        bytes.fromhex("2222222222222222"),
    ]

    wallet_manager, sent_txs = _wallet_manager_fixed_nonce(nonce=7)
    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = w3

    executor = MintExecutor(
        gas_manager=GasManager(GasConfig()),
        rpc_manager=rpc_manager,
        wallet_manager=wallet_manager,
        error_analyzer=ErrorAnalyzer(),
        recovery_executor=RecoveryExecutor(rpc_manager, wallet_manager),
    )

    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
        receipt_timeout=1,
    )

    # Attempt 1 broadcasts + times out waiting. Attempt 2 must check the
    # ORIGINAL tx via get_transaction_receipt before sending anything new.
    assert w3.eth.get_transaction_receipt.call_count == 1
    assert len(sent_txs) == 2, "should replace, not skip straight to a 3rd fresh tx"
    assert sent_txs[0]["nonce"] == sent_txs[1]["nonce"] == 7, (
        "replacement must reuse the original nonce, not increment to a new one"
    )
    assert sent_txs[1]["maxFeePerGas"] > sent_txs[0]["maxFeePerGas"], (
        "replacement tx must bump gas above the original"
    )
    # wallet_manager.get_nonce should only be called ONCE (attempt 1) — a
    # fresh/new nonce must never be fetched for the replacement.
    assert wallet_manager.get_nonce.call_count == 1


# ============================================================
# Regression tests: MINT_NOT_STARTED retryable bug and unused
# REFRESH_NONCE result (found during v5_FIXED review)
# ============================================================

def test_mint_not_started_waits_instead_of_aborting():
    """MINT_NOT_STARTED must not immediately break the retry loop. Previously
    retryable=False made `if not retryable: break` abort on attempt 1 despite
    the suggested action being WAIT_UNTIL_START, so a bot started slightly
    ahead of a drop would just give up instead of waiting for it to open."""
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.side_effect = Exception(
        "execution reverted: Public sale has not started"
    )
    executor = _build_executor(w3=w3)  # mocked recovery_executor — no real sleeps
    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
        max_start_wait_attempts=5,
    )
    assert result["success"] is False
    assert result["error"]["category"] == "mint_not_started"
    # Must have kept polling past the generic max_attempts budget using the
    # separate start-wait budget, not stopped dead at attempt 1 (or 3).
    assert result["attempts"] > 3


def test_refresh_nonce_result_is_actually_used():
    """Regression: RecoveryExecutor's REFRESH_NONCE result (new_nonce) was
    computed but never read by mint(). A stuck pending_tx_hash whose nonce
    got consumed by something else (resend rejected as 'nonce too low')
    would keep retrying that same stale nonce until max_attempts ran out,
    instead of picking up the refreshed one."""
    w3 = _mock_w3()
    w3.eth.wait_for_transaction_receipt.side_effect = [
        TimeExhausted("timeout"),  # attempt 1: broadcast ok, wait times out
        {"status": 1, "gasUsed": 80000, "transactionHash": bytes.fromhex("2222222222222222")},
    ]
    w3.eth.get_transaction_receipt.side_effect = [
        TransactionNotFound("still pending"),  # attempt 2: pending-tx check at top of loop
        TransactionNotFound("still pending"),  # attempt 2: re-verify before abandoning, in the
                                                # nonce-too-low/REFRESH_NONCE handler — a second,
                                                # separate call the test previously didn't stub,
                                                # so it failed with StopIteration every run
    ]
    w3.eth.send_raw_transaction.side_effect = [
        bytes.fromhex("1111111111111111"),  # attempt 1: broadcasts fine
        Exception("nonce too low"),          # attempt 2: replacement rejected — nonce used elsewhere
        bytes.fromhex("2222222222222222"),   # attempt 3: fresh nonce succeeds
    ]

    wallet_manager, sent_txs = _wallet_manager_fixed_nonce(nonce=7)
    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = w3

    def _recovery_side_effect(analyzed, context):
        if analyzed.category == ErrorCategory.NONCE_TOO_LOW:
            return {"executed": True, "action": "refresh_nonce", "new_nonce": 9}
        return {"executed": True, "action": analyzed.suggested_action.value}

    recovery_executor = MagicMock(spec=RecoveryExecutor)
    recovery_executor.execute.side_effect = _recovery_side_effect

    executor = MintExecutor(
        gas_manager=GasManager(GasConfig()),
        rpc_manager=rpc_manager,
        wallet_manager=wallet_manager,
        error_analyzer=ErrorAnalyzer(),
        recovery_executor=recovery_executor,
    )

    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
        receipt_timeout=1,
    )

    assert result["success"] is True
    assert len(sent_txs) == 3
    assert sent_txs[0]["nonce"] == 7  # original broadcast
    assert sent_txs[1]["nonce"] == 7  # same-nonce replacement, rejected
    assert sent_txs[2]["nonce"] == 9, (
        "must use the refreshed nonce from the REFRESH_NONCE recovery result, "
        "not keep retrying the stale nonce 7"
    )
    # get_nonce is only the wallet's own local-fallback path (attempt 1); the
    # refreshed nonce for attempt 3 comes from recovery_result, not a second
    # wallet_manager.get_nonce call.
    assert wallet_manager.get_nonce.call_count == 1


# ============================================================
# Regression tests: BUG#25 (cross-wallet rpc_url leak) and BUG#26
# (MINT_NOT_STARTED wait budget killed by one interleaved error)
# ============================================================

def test_context_rpc_url_comes_from_this_wallets_own_w3():
    """BUG#25 regression: context['rpc_url'] must be derived from THIS call's
    own w3.provider, not RPCManager.get_last_url(chain) — a value shared
    across every wallet thread in a parallel session. A concurrent wallet's
    get_web3()/switch call can overwrite get_last_url() in between, which
    would make mark_failure()/exclude target a URL this wallet never used."""
    w3 = _mock_w3()
    w3.provider.endpoint_uri = "https://this-wallets-own-endpoint.example.com"
    w3.eth.send_raw_transaction.side_effect = Exception("connection reset")

    executor = _build_executor(w3=w3)
    # Simulate the cross-wallet contamination scenario: shared RPCManager
    # state now points at a URL a DIFFERENT wallet is using.
    executor.rpc_manager.get_last_url.return_value = "https://stolen-by-another-wallet.example.com"

    executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=2,
    )

    passed_context = executor.recovery_executor.execute.call_args.args[1]
    assert passed_context["rpc_url"] == "https://this-wallets-own-endpoint.example.com"
    assert passed_context["rpc_url"] != "https://stolen-by-another-wallet.example.com"


def test_mint_not_started_survives_one_interleaved_transient_error():
    """BUG#26 regression: previously, once `attempt` exceeded max_attempts,
    the wait loop's only continuation path required the LAST error to be
    MINT_NOT_STARTED specifically. A single different-but-retryable error
    interleaved mid-poll (e.g. a connection blip on a hammered public RPC —
    exactly what a hot mint looks like) killed the whole ~5min wait budget
    instantly. This asserts the poll survives that interleaving and keeps
    counting against start_wait_attempts instead of aborting on the spot."""
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.side_effect = [
        Exception("execution reverted: Public sale has not started"),
        Exception("execution reverted: Public sale has not started"),
        Exception("execution reverted: Public sale has not started"),
        Exception("connection reset"),  # interleaved, NOT mint_not_started
        Exception("execution reverted: Public sale has not started"),
        Exception("execution reverted: Public sale has not started"),
    ]
    executor = _build_executor(w3=w3)
    result = executor.mint(
        chain="eth",
        contract_address="0x" + "2" * 40,
        calldata="0xabcdef",
        max_attempts=3,
        max_start_wait_attempts=5,
    )
    assert result["success"] is False
    # Pre-fix, this would have stopped at attempt 4 (right after the
    # interleaved "connection reset") with error category != mint_not_started.
    assert result["attempts"] == 6
    assert result["error"]["category"] == "mint_not_started"


# ============================================================
# FIX B / C — fee-field hygiene, backoff, gas cap, JSON safety
# ============================================================

def _capture_signed_tx(w3):
    """Executor that records the tx handed to a real eth_account signer."""
    captured = {}
    wm = _signing_wallet_manager(record_into=captured)
    return _build_executor(w3=w3, wallet_manager=wm), captured


def _legacy_w3():
    """RPC that reports no baseFeePerGas -> GasManager falls back to legacy."""
    w3 = _mock_w3()
    w3.eth.get_block.return_value = {}          # no baseFeePerGas
    w3.eth.gas_price = Web3.to_wei(25, "gwei")
    return w3


def test_legacy_tx_carries_no_type_key():
    """FIX B: `type: 0` made eth_account raise `Unknown Transaction type: 0`,
    which the broad except swallowed into a meaningless UNKNOWN retry."""
    w3 = _legacy_w3()
    executor, tx = _capture_signed_tx(w3)
    executor.mint("base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=1)

    assert "gasPrice" in tx
    assert "type" not in tx
    assert "maxFeePerGas" not in tx


def test_overrides_never_mix_fee_models():
    """FIX C1: overriding maxFeePerGas on top of a legacy fee set used to leave
    gasPrice AND maxFeePerGas on the same tx, which eth_account rejects."""
    w3 = _legacy_w3()
    executor, tx = _capture_signed_tx(w3)
    executor.mint(
        "base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=1,
        gas_price_overrides={"maxFeePerGas": Web3.to_wei(50, "gwei")},
    )

    assert "gasPrice" not in tx
    assert tx["maxFeePerGas"] == Web3.to_wei(50, "gwei")
    # a type-2 tx must be complete, or signing fails on the missing field
    assert "maxPriorityFeePerGas" in tx
    assert tx["maxPriorityFeePerGas"] <= tx["maxFeePerGas"]
    assert tx["type"] == 2


def test_switch_rpc_actually_backs_off(sleep_calls):
    """FIX C2: SWITCH_RPC sets wait_seconds but RecoveryExecutor never sleeps on
    it, and the loop's `wait_seconds == 0` guard then skipped its own backoff —
    so retries fired microseconds apart at an RPC that had just 429'd us."""
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.side_effect = Exception("429 Too Many Requests")

    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = w3
    wallet_manager = MagicMock(spec=WalletManager)
    account = MagicMock()
    account.address = "0x" + "1" * 40
    account.sign_transaction.return_value = MagicMock(raw_transaction=b"signed")
    wallet_manager.get_account.return_value = account
    wallet_manager.get_nonce.return_value = 5

    executor = MintExecutor(
        gas_manager=GasManager(GasConfig()),
        rpc_manager=rpc_manager,
        wallet_manager=wallet_manager,
        recovery_executor=RecoveryExecutor(rpc_manager, wallet_manager),  # real one
    )
    result = executor.mint("base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=3)

    assert result["success"] is False
    # one backoff between each pair of attempts
    assert len(sleep_calls) >= result["attempts"] - 1
    assert all(s > 0 for s in sleep_calls)


def test_gas_cap_saturation_aborts_instead_of_looping():
    """FIX C3: at the cap, a bump is a no-op, so 'underpriced' -> INCREASE_GAS ->
    identical fee -> 'underpriced' looped until max_attempts for no reason."""
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.side_effect = Exception(
        "replacement transaction underpriced"
    )

    rpc_manager = MagicMock(spec=RPCManager)
    rpc_manager.get_web3.return_value = w3
    wallet_manager = MagicMock(spec=WalletManager)
    account = MagicMock()
    account.address = "0x" + "1" * 40
    account.sign_transaction.return_value = MagicMock(raw_transaction=b"signed")
    wallet_manager.get_account.return_value = account
    wallet_manager.get_nonce.return_value = 5

    executor = MintExecutor(
        gas_manager=GasManager(GasConfig(max_gas_price_gwei=1)),  # base fee is 20 -> pinned
        rpc_manager=rpc_manager,
        wallet_manager=wallet_manager,
        recovery_executor=RecoveryExecutor(rpc_manager, wallet_manager),
    )
    result = executor.mint("base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=5)

    assert result["success"] is False
    assert result["gas_cap_reached"] is True
    assert result["attempts"] == 1              # bailed immediately, not after 5
    assert "MAX_GAS_PRICE_GWEI" in result["error"]["user_message"]


def test_result_is_json_serializable():
    """FIX C4: receipts carry HexBytes, so json.dumps() on the result blew up in
    the agent layer."""
    import json

    w3 = _mock_w3()
    w3.eth.wait_for_transaction_receipt.return_value = {
        "status": 1,
        "gasUsed": 80000,
        "transactionHash": bytes.fromhex("abcdef1234567890"),
        "logs": [{"data": bytes.fromhex("00ff"), "topics": [bytes.fromhex("aa")]}],
    }
    executor = _build_executor(w3=w3)
    result = executor.mint("base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=1)

    assert result["success"] is True
    encoded = json.dumps(result)                # would raise TypeError before
    assert "0xabcdef1234567890" in encoded


# ============================================================
# Meta-test: keep the harness honest
# ============================================================

def test_harness_signer_actually_validates():
    """Guard against someone swapping the real signer back for a MagicMock.

    If this test ever passes trivially, the whole suite stops being able to
    catch malformed transactions — which is how `type: 0` survived 82 tests.
    """
    account = Account.from_key(TEST_PRIVATE_KEY)
    base = {"to": "0x" + "2" * 40, "value": 0, "nonce": 0,
            "gas": 21000, "chainId": 8453, "data": "0x"}

    # a legacy tx tagged type 0 — the FIX B bug
    with pytest.raises(TypeError):
        account.sign_transaction({**base, "gasPrice": 10 ** 10, "type": 0})

    # both fee models at once — the FIX C1 bug
    with pytest.raises(TypeError):
        account.sign_transaction({
            **base, "gasPrice": 10 ** 10, "maxFeePerGas": 10 ** 10, "type": 2,
        })

    # and the shapes the bot now produces must sign cleanly
    account.sign_transaction({**base, "gasPrice": 10 ** 10})
    account.sign_transaction({
        **base, "maxFeePerGas": 10 ** 10, "maxPriorityFeePerGas": 10 ** 9, "type": 2,
    })


def test_both_fee_paths_broadcast_successfully():
    """End-to-end: EIP-1559 and legacy both make it past signing to the wire."""
    eip1559 = _mock_w3()
    executor, tx_1559 = _capture_signed_tx(eip1559)
    executor.mint("base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=1)
    assert eip1559.eth.send_raw_transaction.called
    assert tx_1559["type"] == 2

    legacy = _legacy_w3()
    executor2, tx_legacy = _capture_signed_tx(legacy)
    executor2.mint("base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=1)
    assert legacy.eth.send_raw_transaction.called
    assert "type" not in tx_legacy


# ============================================================
# Pre-sign fast path
# ============================================================

def _fresh_w3():
    w3 = _mock_w3()
    w3.eth.send_raw_transaction.return_value = bytes.fromhex("abcdef1234567890")
    return w3


def test_prepare_mint_never_estimates_gas():
    """The whole point of preparing early is that the drop isn't open, so
    eth_estimateGas would revert with NotActive. gas_limit is required."""
    w3 = _fresh_w3()
    w3.eth.estimate_gas.side_effect = ContractLogicError("NotActive(1, 2, 3)")
    executor = _build_executor(w3=w3)

    prepared = executor.prepare_mint(
        "base", "0x" + "2" * 40, "0xdeadbeef", gas_limit=250_000, value=10 ** 16
    )

    assert w3.eth.estimate_gas.called is False
    assert prepared.gas_limit == 250_000
    assert prepared.nonce == 5
    assert prepared.raw_transaction                      # really signed
    assert w3.eth.send_raw_transaction.called is False   # not broadcast yet


def test_hot_path_is_a_single_rpc_call():
    """Compare RPC round trips before the wire: mint() vs fire_prepared()."""
    # baseline: full mint()
    w3_full = _fresh_w3()
    _build_executor(w3=w3_full).mint(
        "base", "0x" + "2" * 40, "0xdeadbeef", max_attempts=1
    )
    full_calls = (
        w3_full.eth.get_transaction_count.call_count
        + w3_full.eth.estimate_gas.call_count
        + w3_full.eth.get_block.call_count
    )

    # pre-signed: prepare off the hot path, then fire
    w3_pre = _fresh_w3()
    ex = _build_executor(w3=w3_pre)
    prepared = ex.prepare_mint(
        "base", "0x" + "2" * 40, "0xdeadbeef", gas_limit=250_000
    )
    w3_pre.eth.get_transaction_count.reset_mock()
    w3_pre.eth.estimate_gas.reset_mock()
    w3_pre.eth.get_block.reset_mock()

    result = ex.fire_prepared(prepared, wait_for_receipt=False)

    hot_calls = (
        w3_pre.eth.get_transaction_count.call_count
        + w3_pre.eth.estimate_gas.call_count
        + w3_pre.eth.get_block.call_count
    )
    assert full_calls >= 2, f"expected the full path to be chatty, got {full_calls}"
    assert hot_calls == 0, f"hot path did {hot_calls} extra RPC calls"
    assert result["success"] is True
    assert result["pending"] is True


def test_fire_prepared_recommends_fallback_on_stale_nonce():
    """A pre-signed tx can't be re-signed with a new nonce, so a stale nonce
    must hand off to the full loop rather than be retried in place."""
    w3 = _fresh_w3()
    ex = _build_executor(w3=w3)
    prepared = ex.prepare_mint("base", "0x" + "2" * 40, "0xdeadbeef", gas_limit=250_000)

    w3.eth.send_raw_transaction.side_effect = Exception("nonce too low")
    result = ex.fire_prepared(prepared)

    assert result["success"] is False
    assert result["fallback_recommended"] is True
    assert result["error"]["category"] == "nonce_too_low"


def test_fire_prepared_does_not_fall_back_on_permanent_error():
    """Sold out won't be fixed by rebuilding the transaction."""
    w3 = _fresh_w3()
    ex = _build_executor(w3=w3)
    prepared = ex.prepare_mint("base", "0x" + "2" * 40, "0xdeadbeef", gas_limit=250_000)

    w3.eth.send_raw_transaction.side_effect = ContractLogicError(
        "MintQuantityExceedsMaxSupply(101, 100)"
    )
    result = ex.fire_prepared(prepared)

    assert result["fallback_recommended"] is False
    assert result["error"]["category"] == "sold_out"


def test_fire_prepared_reports_reverted_tx_as_failure():
    w3 = _fresh_w3()
    w3.eth.wait_for_transaction_receipt.return_value = {"status": 0, "gasUsed": 60000}
    ex = _build_executor(w3=w3)
    prepared = ex.prepare_mint("base", "0x" + "2" * 40, "0xdeadbeef", gas_limit=250_000)

    result = ex.fire_prepared(prepared)

    assert result["success"] is False
    assert result["fallback_recommended"] is False   # nonce is spent
    assert result["error"]["category"] == "contract_revert"
