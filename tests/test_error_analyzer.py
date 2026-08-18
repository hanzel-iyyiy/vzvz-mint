"""
Basic test template for ErrorAnalyzer (Phase 1)
Run with: python -m pytest tests/test_error_analyzer.py -s
"""

import pytest
from web3.exceptions import ContractLogicError, TimeExhausted
from scripts.error_analyzer import ErrorAnalyzer, ErrorCategory, RecoveryAction


def test_nonce_too_low_classification():
    analyzer = ErrorAnalyzer()
    error = Exception("nonce too low")
    result = analyzer.analyze(error)

    assert result.category == ErrorCategory.NONCE_TOO_LOW
    assert result.retryable is True
    assert result.suggested_action == RecoveryAction.REFRESH_NONCE
    assert result.confidence >= 0.9


def test_insufficient_funds_is_permanent():
    analyzer = ErrorAnalyzer()
    error = Exception("insufficient funds for transfer")
    result = analyzer.analyze(error)

    assert result.category == ErrorCategory.INSUFFICIENT_FUNDS
    assert result.retryable is False
    assert result.suggested_action == RecoveryAction.SKIP_WALLET


def test_sold_out_is_permanent():
    analyzer = ErrorAnalyzer()
    error = Exception("sold out")
    result = analyzer.analyze(error)

    assert result.category == ErrorCategory.SOLD_OUT
    assert result.retryable is False


def test_metrics_counter_increases():
    analyzer = ErrorAnalyzer()
    analyzer.reset_metrics()

    analyzer.analyze(Exception("nonce too low"))
    analyzer.analyze(Exception("rate limit"))

    metrics = analyzer.get_metrics()
    assert metrics["nonce_too_low"] == 1
    assert metrics["rate_limit"] == 1


def test_analyzed_to_dict_shape():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(Exception("mint not active"))
    data = analyzer.analyzed_to_dict(result)

    assert "category" in data
    assert "retryable" in data
    assert "suggested_action" in data
    assert isinstance(data["confidence"], float)


# --- Regression tests for the rule-ordering bug -----------------------------
# ContractLogicError is what web3.py actually raises on a real on-chain revert
# with a reason string. It used to be caught by an early isinstance() check
# before the specific mint_state/merkle rules ever saw the message text,
# collapsing everything to generic CONTRACT_REVERT/SKIP_WALLET.

def test_contract_logic_error_not_started_is_specific():
    analyzer = ErrorAnalyzer()
    error = ContractLogicError("execution reverted: Public sale has not started")
    result = analyzer.analyze(error)

    assert result.category == ErrorCategory.MINT_NOT_STARTED
    assert result.suggested_action == RecoveryAction.WAIT_UNTIL_START
    # Regression: this was previously retryable=False, which made
    # MintExecutor's `if not retryable: break` abort immediately instead of
    # waiting for the mint to open — defeating WAIT_UNTIL_START entirely.
    assert result.retryable is True
    assert result.wait_seconds > 0


def test_contract_logic_error_merkle_is_specific():
    analyzer = ErrorAnalyzer()
    error = ContractLogicError("execution reverted: Invalid merkle proof")
    result = analyzer.analyze(error)

    assert result.category == ErrorCategory.INVALID_MERKLE_PROOF


def test_contract_logic_error_unrecognized_still_falls_back():
    analyzer = ErrorAnalyzer()
    error = ContractLogicError("execution reverted: some brand new revert reason")
    result = analyzer.analyze(error)

    assert result.category == ErrorCategory.CONTRACT_REVERT
    assert result.suggested_action == RecoveryAction.SKIP_WALLET


def test_time_exhausted_still_rpc_timeout():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(TimeExhausted("timeout"))

    assert result.category == ErrorCategory.RPC_TIMEOUT
    assert result.retryable is True


# --- Regression tests: SWITCH_RPC must actually be reachable ----------------
# Previously no rule ever produced SWITCH_RPC (all RPC-level failures mapped
# to RETRY_BACKOFF), so RPCManager's multi-RPC failover was dead code despite
# being an advertised feature and having its own (isolated, hand-mocked) test
# in test_mint_executor.py. These test the real rules, not a hand-built
# AnalyzedError, so they fail if that regresses.

def test_429_rate_limit_switches_rpc():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(Exception("HTTP 429: too many requests"))

    assert result.category == ErrorCategory.RATE_LIMIT
    assert result.suggested_action == RecoveryAction.SWITCH_RPC
    assert result.retryable is True


def test_503_switches_rpc():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(Exception("503 Service Unavailable"))

    assert result.category == ErrorCategory.TEMPORARY_RPC_FAILURE
    assert result.suggested_action == RecoveryAction.SWITCH_RPC


def test_connection_error_switches_rpc():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(Exception("Connection unreachable"))

    assert result.category == ErrorCategory.NETWORK_DISCONNECT
    assert result.suggested_action == RecoveryAction.SWITCH_RPC

# ============================================================
# FIX A — real SeaDrop Solidity custom errors
# Every one of these previously collapsed into generic
# CONTRACT_REVERT / SKIP_WALLET, because the rules only matched
# require()-style sentences with spaces in them.
# ============================================================

def test_seadrop_not_active_before_start_waits():
    analyzer = ErrorAnalyzer()
    # NotActive(currentTimestamp, startTimestamp, endTimestamp)
    err = ContractLogicError("NotActive(1721000000, 1721003600, 1721007200)")
    result = analyzer.analyze(err)

    assert result.category == ErrorCategory.MINT_NOT_STARTED
    assert result.suggested_action == RecoveryAction.WAIT_UNTIL_START
    assert result.retryable is True
    # the on-chain timestamps are surfaced instead of blind 5s polling
    assert result.extra_info["seconds_until_start"] == 3600
    assert result.extra_info["start_timestamp"] == 1721003600
    # per-attempt sleep stays bounded so the loop remains responsive
    assert 0 < result.wait_seconds <= 30


def test_seadrop_not_active_after_end_is_permanent():
    analyzer = ErrorAnalyzer()
    err = ContractLogicError("NotActive(1721009999, 1721003600, 1721007200)")
    result = analyzer.analyze(err)

    # same custom error, opposite meaning — decided by the timestamps
    assert result.category == ErrorCategory.MINT_ENDED
    assert result.retryable is False


def test_seadrop_max_supply_is_sold_out():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(ContractLogicError("MintQuantityExceedsMaxSupply(101, 100)"))

    assert result.category == ErrorCategory.SOLD_OUT
    assert result.retryable is False
    assert result.extra_info["max_supply"] == 100


def test_seadrop_per_wallet_limit_is_distinct_from_sold_out():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(
        ContractLogicError("MintQuantityExceedsMaxMintedPerWallet(3, 2)")
    )

    assert result.category == ErrorCategory.WALLET_LIMIT_REACHED
    assert result.suggested_action == RecoveryAction.SKIP_WALLET
    assert result.extra_info["allowed"] == 2


def test_seadrop_invalid_proof_is_merkle():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(ContractLogicError("InvalidProof()"))
    assert result.category == ErrorCategory.INVALID_MERKLE_PROOF


def test_seadrop_incorrect_payment_reports_required_value():
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(
        ContractLogicError("IncorrectPayment(10000000000000000, 20000000000000000)")
    )

    assert result.category == ErrorCategory.INCORRECT_PAYMENT
    assert result.retryable is False          # retrying the same value can't work
    assert result.extra_info["required_wei"] == 20000000000000000


def test_seadrop_signer_and_gating_errors_are_permanent():
    analyzer = ErrorAnalyzer()
    assert analyzer.analyze(
        ContractLogicError("SignerNotPresent()")
    ).category == ErrorCategory.INVALID_SIGNATURE
    assert analyzer.analyze(
        ContractLogicError("TokenGatedTokenIdAlreadyRedeemed(1, 2, 3)")
    ).category == ErrorCategory.NOT_ALLOWED


def test_camel_split_does_not_break_unsplit_matching():
    """Regression guard: normalization must keep the raw form searchable too,
    so patterns written without spaces (e.g. "starttime") still match."""
    analyzer = ErrorAnalyzer()
    result = analyzer.analyze(Exception("revert: startTime not reached"))
    assert result.category == ErrorCategory.MINT_NOT_STARTED
