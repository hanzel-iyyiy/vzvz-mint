#!/usr/bin/env python3
"""
SeaDrop Auto-Mint Bot v5.0 — Advanced Error Analyzer (Phase 1)
==============================================================
Improved from v4.11:
- Added structured logging + per-category metrics
- Added analyzed_to_dict() for Hermes agent reasoning
- Enhanced docstrings and type hints
- Minor improvements for L2 compatibility comments
- Still fully compatible with RecoveryExecutor from v4.10

This module is standalone and can be used independently or inside Hermes Skill.
"""

import logging
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Callable

from web3.exceptions import TimeExhausted, TransactionNotFound, ContractLogicError

# ============================================================
# ERROR TEXT NORMALIZATION (FIX A)
# ============================================================
# Solidity custom errors arrive as PascalCase identifiers with no spaces
# ("MintQuantityExceedsMaxSupply(101, 100)"), while require()-style reverts
# arrive as human sentences ("Public sale has not started"). Every rule below
# used to match only the second form, so EVERY real SeaDrop custom error fell
# through to the generic CONTRACT_REVERT/SKIP_WALLET catch-all.
#
# We match against BOTH forms: the raw lowercased text and a camel-split
# variant, joined by a separator that can't create spurious word boundaries.
# Keeping the raw form matters — patterns like "starttime" must still match if
# a node reports it unsplit.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _normalize_error_text(error: Exception) -> str:
    """Lowercased raw message + camel-split variant, for rule matching."""
    raw = str(error)
    spaced = _CAMEL_BOUNDARY.sub(" ", raw)
    if spaced == raw:
        return raw.lower()
    return f"{raw.lower()} || {spaced.lower()}"


def _parse_error_args(error_str: str) -> List[int]:
    """Extract the numeric args of a custom error, e.g. NotActive(a, b, c)."""
    match = re.search(r"\(([^)]*)\)", error_str)
    if not match:
        return []
    return [int(n) for n in re.findall(r"\b\d+\b", match.group(1))]


# ============================================================
# ENUMS & DATACLASSES
# ============================================================

class RecoveryAction(str, Enum):
    RETRY = "retry"
    RETRY_BACKOFF = "retry_backoff"
    REFRESH_NONCE = "refresh_nonce"
    INCREASE_GAS = "increase_gas"
    SWITCH_RPC = "switch_rpc"
    WAIT_UNTIL_START = "wait_until_start"
    SKIP_WALLET = "skip_wallet"
    ABORT_WALLET = "abort_wallet"


@dataclass
class AnalyzedError:
    category: "ErrorCategory"
    original_exception: Exception
    suggested_action: RecoveryAction
    retryable: bool
    wait_seconds: float = 0.0
    confidence: float = 1.0
    extra_info: Dict[str, Any] = field(default_factory=dict)
    user_message: str = ""


class ErrorCategory(str, Enum):
    # Retryable (temporary)
    RPC_TIMEOUT = "rpc_timeout"
    RATE_LIMIT = "rate_limit"
    NETWORK_DISCONNECT = "network_disconnect"
    NONCE_TOO_LOW = "nonce_too_low"
    REPLACEMENT_UNDERPRICED = "replacement_underpriced"
    TEMPORARY_RPC_FAILURE = "temporary_rpc_failure"
    MINT_NOT_STARTED = "mint_not_started"  # wait-and-retry, not permanent

    # Permanent (do not retry)
    INSUFFICIENT_FUNDS = "insufficient_funds"
    CONTRACT_PAUSED = "contract_paused"
    MINT_ENDED = "mint_ended"
    INVALID_MERKLE_PROOF = "invalid_merkle_proof"
    INVALID_SIGNATURE = "invalid_signature"
    SOLD_OUT = "sold_out"
    MINT_CLOSED = "mint_closed"
    CONTRACT_REVERT = "contract_revert"
    INVALID_CALLDATA = "invalid_calldata"
    UNKNOWN_PERMANENT = "unknown_permanent"
    # FIX A: SeaDrop-specific permanent conditions, previously all collapsed
    # into generic CONTRACT_REVERT
    WALLET_LIMIT_REACHED = "wallet_limit_reached"
    INCORRECT_PAYMENT = "incorrect_payment"
    NOT_ALLOWED = "not_allowed"

    # Fallback
    UNKNOWN = "unknown"


# ============================================================
# ADVANCED ERROR ANALYZER (Rule-based + Metrics)
# ============================================================

class ErrorAnalyzer:
    """
    Advanced, extensible Error Analyzer for SeaDrop-style NFT mints.

    Features:
    - Ordered rule matching (most specific first)
    - Clear retryable vs permanent classification
    - Confidence scoring
    - Built-in metrics (error_counts per category)
    - Structured output via analyzed_to_dict() for AI agents / Hermes
    - Easy to extend: just add new rule method to _register_default_rules

    Supports Ethereum Mainnet + L2s (Base, Arbitrum, Optimism, etc.).
    Some L2s may have slightly different revert strings — rules are designed to be robust.
    """

    def __init__(self):
        self.rules: List[Callable[[Exception, Dict], Optional[AnalyzedError]]] = []
        self.error_counts: Dict[ErrorCategory, int] = {cat: 0 for cat in ErrorCategory}
        # BUG#24: error_counts is shared-singleton across all wallet threads in
        # start_mint_session(parallel=True). `self.error_counts[cat] += 1` is a
        # non-atomic read-modify-write — concurrent increments from multiple
        # wallets erroring at the same time (very common: e.g. a shared RPC
        # rate-limiting all of them at once) can lose updates and silently
        # corrupt get_metrics(). Guarded by this lock.
        self._metrics_lock = threading.Lock()
        self.logger = logging.getLogger(__name__)
        self._register_default_rules()

    def _register_default_rules(self):
        """Register rules from most specific to most general."""
        self.rules = [
            self._rule_web3_timeout_exceptions,
            self._rule_http_status_codes,
            self._rule_rate_limit,
            self._rule_nonce_issues,
            self._rule_gas_price_issues,
            self._rule_insufficient_funds,
            # FIX A: SeaDrop custom errors are matched by name BEFORE the
            # generic string rules. These are the most specific signals we get
            # and several of them (NotActive) carry on-chain timestamps.
            self._rule_seadrop_custom_errors,
            # NOTE: order matters below. mint_state / merkle_and_signature MUST run
            # before contract_reverts, because contract_reverts has a generic
            # "revert"/"execution reverted"/ContractLogicError catch-all that would
            # otherwise swallow these more specific cases first (this was the v5
            # rule-ordering bug: ContractLogicError("... has not started") was being
            # classified as generic CONTRACT_REVERT/SKIP_WALLET instead of
            # MINT_NOT_STARTED/WAIT_UNTIL_START).
            self._rule_mint_state_errors,
            self._rule_merkle_and_signature,
            self._rule_contract_reverts,
            self._rule_network_and_connection,
            self._rule_fallback_unknown,
        ]

    def analyze(
        self, error: Exception, context: Optional[Dict[str, Any]] = None
    ) -> AnalyzedError:
        """
        Main entrypoint. Runs rules in order and returns first match.
        Increments internal metrics.
        """
        context = context or {}
        for rule in self.rules:
            result = rule(error, context)
            if result:
                with self._metrics_lock:
                    self.error_counts[result.category] += 1
                self.logger.debug(
                    f"Classified as {result.category.value} | action={result.suggested_action.value} | "
                    f"retryable={result.retryable} | confidence={result.confidence}"
                )
                return result

        # Should never reach here
        return self._create_analyzed_error(
            ErrorCategory.UNKNOWN, error, RecoveryAction.RETRY_BACKOFF, True, 0.3
        )

    # ============================================================
    # RULE IMPLEMENTATIONS (unchanged from v4.11, only minor L2 comments)
    # ============================================================

    def _rule_web3_timeout_exceptions(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        """Only handles RPC-level timeout/not-found. ContractLogicError is intentionally
        NOT handled here — its message needs to flow through the specific string-matching
        rules (mint_state, merkle/signature, sold-out, etc.) first. It still gets caught
        by _rule_contract_reverts as a generic fallback if nothing more specific matches."""
        if isinstance(error, (TimeExhausted, TransactionNotFound)):
            return self._create_analyzed_error(
                ErrorCategory.RPC_TIMEOUT, error, RecoveryAction.RETRY_BACKOFF, True, 0.95,
                wait_seconds=2.0, user_message="RPC timeout / transaction not found"
            )
        return None

    def _rule_http_status_codes(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if "429" in error_str or "too many requests" in error_str:
            # Rate limits are quota-per-endpoint — switching RPC is the actual
            # fix, not waiting on the same one (was RETRY_BACKOFF, dead-ended
            # since no rule ever suggested SWITCH_RPC and RPCManager's
            # failover was consequently never exercised).
            return self._create_analyzed_error(
                ErrorCategory.RATE_LIMIT, error, RecoveryAction.SWITCH_RPC, True, 0.9,
                wait_seconds=0.5, user_message="Rate limit (429)"
            )
        if any(code in error_str for code in ["502", "503", "504", "connection reset", "service unavailable"]):
            # Node-level failure on this specific endpoint — switch rather
            # than retry the same broken node.
            return self._create_analyzed_error(
                ErrorCategory.TEMPORARY_RPC_FAILURE, error, RecoveryAction.SWITCH_RPC, True, 0.85,
                wait_seconds=0.5, user_message="Temporary RPC / server error"
            )
        return None

    def _rule_rate_limit(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if any(x in error_str for x in ["rate limit", "rate_limit", "too many requests"]):
            return self._create_analyzed_error(
                ErrorCategory.RATE_LIMIT, error, RecoveryAction.SWITCH_RPC, True, 0.92,
                wait_seconds=0.5
            )
        return None

    def _rule_nonce_issues(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if "nonce too low" in error_str:
            return self._create_analyzed_error(
                ErrorCategory.NONCE_TOO_LOW, error, RecoveryAction.REFRESH_NONCE, True, 0.98,
                wait_seconds=0.3, user_message="Nonce too low - refresh needed"
            )
        if "replacement transaction underpriced" in error_str:
            return self._create_analyzed_error(
                ErrorCategory.REPLACEMENT_UNDERPRICED, error, RecoveryAction.INCREASE_GAS, True, 0.95,
                wait_seconds=0.8
            )
        return None

    def _rule_gas_price_issues(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if "gas price too low" in error_str or "underpriced" in error_str:
            return self._create_analyzed_error(
                ErrorCategory.REPLACEMENT_UNDERPRICED, error, RecoveryAction.INCREASE_GAS, True, 0.9
            )
        return None

    def _rule_insufficient_funds(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if any(x in error_str for x in ["insufficient funds", "insufficient balance", "insufficient eth"]):
            return self._create_analyzed_error(
                ErrorCategory.INSUFFICIENT_FUNDS, error, RecoveryAction.SKIP_WALLET, False, 0.98,
                user_message="Insufficient funds for mint + gas"
            )
        return None

    def _rule_contract_reverts(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)

        permanent_patterns = {
            ErrorCategory.SOLD_OUT: [r"\bsold out\b", r"\bmax supply\b", r"\bexceeds max supply\b"],
            ErrorCategory.MINT_CLOSED: [r"\bmint closed\b", r"\bsale closed\b", r"\bminting closed\b"],
            ErrorCategory.CONTRACT_PAUSED: [r"\bpaused\b", r"\bcontract is paused\b"],
            # BUG#22: bare \bcalldata\b matched ANY message containing the word
            # (e.g. transient "calldata size exceeds block gas limit" congestion
            # errors), permanently SKIP_WALLET-ing a wallet mid-mint for what may
            # be a retryable condition. Now requires an invalid/malformed qualifier.
            ErrorCategory.INVALID_CALLDATA: [r"\binvalid calldata\b", r"\binvalid data\b", r"\bmalformed calldata\b"],
        }

        for category, patterns in permanent_patterns.items():
            for pat in patterns:
                if re.search(pat, error_str):
                    return self._create_analyzed_error(
                        category, error, RecoveryAction.SKIP_WALLET, False, 0.9
                    )

        # BUG#10 fix: empty-message ContractLogicError may be a transient RPC
        # issue rather than a genuine on-chain revert. Treat it as retryable
        # (RETRY_BACKOFF) instead of permanently skipping the wallet.
        is_cle = isinstance(error, ContractLogicError)
        msg_stripped = error_str.strip()
        if (is_cle or "revert" in error_str or "execution reverted" in error_str) and msg_stripped:
            return self._create_analyzed_error(
                ErrorCategory.CONTRACT_REVERT, error, RecoveryAction.SKIP_WALLET, False, 0.85
            )
        if is_cle and not msg_stripped:
            return self._create_analyzed_error(
                ErrorCategory.UNKNOWN, error, RecoveryAction.RETRY_BACKOFF, True, 0.5,
                wait_seconds=1.0, user_message="Empty ContractLogicError — possibly transient"
            )
        return None

    def _rule_seadrop_custom_errors(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        """FIX A: match SeaDrop / ERC721SeaDrop Solidity custom errors by name.

        These are what a real drop actually reverts with. Matching happens on the
        camel-split text, so `MintQuantityExceedsMaxSupply(101, 100)` is seen as
        "mint quantity exceeds max supply (101, 100)".

        NotActive carries (currentTimestamp, startTimestamp, endTimestamp), which
        tells us whether the drop hasn't opened yet (wait) or is already over
        (skip) — and exactly how long the wait is, instead of blind 5s polling.
        """
        error_str = _normalize_error_text(error)

        if "not active" in error_str:
            args = _parse_error_args(error_str)
            if len(args) >= 3:
                current, start, end = args[0], args[1], args[2]
                if current < start:
                    remaining = start - current
                    return self._create_analyzed_error(
                        ErrorCategory.MINT_NOT_STARTED, error,
                        RecoveryAction.WAIT_UNTIL_START, True, 0.99,
                        # Cap the per-attempt sleep so the recovery loop stays
                        # responsive; the full delta is in extra_info for the
                        # agent to reason about.
                        wait_seconds=max(0.5, min(float(remaining), 30.0)),
                        user_message=f"Drop opens in {remaining}s — waiting",
                        extra_info={
                            "start_timestamp": start,
                            "end_timestamp": end,
                            "seconds_until_start": remaining,
                        },
                    )
                if current >= end:
                    return self._create_analyzed_error(
                        ErrorCategory.MINT_ENDED, error,
                        RecoveryAction.SKIP_WALLET, False, 0.99,
                        user_message="Drop already ended (on-chain endTimestamp passed)",
                        extra_info={"start_timestamp": start, "end_timestamp": end},
                    )
            # No parseable timestamps: can't tell "not open yet" from "over".
            # Waiting is the bounded, non-destructive choice.
            return self._create_analyzed_error(
                ErrorCategory.MINT_NOT_STARTED, error,
                RecoveryAction.WAIT_UNTIL_START, True, 0.75,
                wait_seconds=5.0,
                user_message="Mint stage not active — waiting",
            )

        if "max minted per wallet" in error_str or "max total minted per wallet" in error_str:
            args = _parse_error_args(error_str)
            return self._create_analyzed_error(
                ErrorCategory.WALLET_LIMIT_REACHED, error,
                RecoveryAction.SKIP_WALLET, False, 0.98,
                user_message="This wallet already hit its per-wallet mint limit",
                extra_info={"requested": args[0], "allowed": args[1]} if len(args) >= 2 else {},
            )

        if any(x in error_str for x in ("max supply", "max token supply")):
            args = _parse_error_args(error_str)
            return self._create_analyzed_error(
                ErrorCategory.SOLD_OUT, error,
                RecoveryAction.SKIP_WALLET, False, 0.98,
                user_message="Sold out / exceeds remaining supply",
                extra_info={"requested": args[0], "max_supply": args[1]} if len(args) >= 2 else {},
            )

        if "incorrect payment" in error_str:
            args = _parse_error_args(error_str)
            extra = {"sent_wei": args[0], "required_wei": args[1]} if len(args) >= 2 else {}
            required = f" (contract wants {args[1]} wei)" if len(args) >= 2 else ""
            return self._create_analyzed_error(
                ErrorCategory.INCORRECT_PAYMENT, error,
                RecoveryAction.SKIP_WALLET, False, 0.98,
                user_message=f"Wrong msg.value for this mint{required} — fix `value`, retrying won't help",
                extra_info=extra,
            )

        if "invalid proof" in error_str:
            return self._create_analyzed_error(
                ErrorCategory.INVALID_MERKLE_PROOF, error,
                RecoveryAction.SKIP_WALLET, False, 0.98,
                user_message="Allowlist proof rejected — wallet not on the list, or wrong root",
            )

        if any(x in error_str for x in ("signer not present", "invalid signature", "signature")):
            return self._create_analyzed_error(
                ErrorCategory.INVALID_SIGNATURE, error,
                RecoveryAction.SKIP_WALLET, False, 0.95,
                user_message="Signed-mint signature rejected or signer not registered",
            )

        if any(x in error_str for x in (
            "payer not allowed", "not token owner", "already redeemed",
            "not redeemable", "fee recipient not allowed",
        )):
            return self._create_analyzed_error(
                ErrorCategory.NOT_ALLOWED, error,
                RecoveryAction.SKIP_WALLET, False, 0.95,
                user_message="Wallet/payer not permitted for this mint stage",
            )

        if "quantity cannot be zero" in error_str:
            return self._create_analyzed_error(
                ErrorCategory.INVALID_CALLDATA, error,
                RecoveryAction.SKIP_WALLET, False, 0.98,
                user_message="Mint quantity is zero — calldata is wrong",
            )

        return None

    def _rule_mint_state_errors(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if any(x in error_str for x in ["not started", "starttime", "sale not active", "mint not active"]):
            return self._create_analyzed_error(
                ErrorCategory.MINT_NOT_STARTED, error, RecoveryAction.WAIT_UNTIL_START, True, 0.92,
                wait_seconds=5.0,
                user_message="Mint has not started yet — waiting"
            )
        # BUG#4 fix: use word-boundary regex for "ended" so common substrings
        # like "appended", "suspended", "intended" no longer false-positive
        # into a permanent MINT_ENDED / SKIP_WALLET classification.
        if any(x in error_str for x in ["endtime", "sale ended", "mint ended"]) or re.search(r"\bended\b", error_str):
            return self._create_analyzed_error(
                ErrorCategory.MINT_ENDED, error, RecoveryAction.SKIP_WALLET, False, 0.93
            )
        return None

    def _rule_merkle_and_signature(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if any(x in error_str for x in ["merkle", "invalid proof", "proof verification"]):
            return self._create_analyzed_error(
                ErrorCategory.INVALID_MERKLE_PROOF, error, RecoveryAction.SKIP_WALLET, False, 0.96,
                user_message="Invalid Merkle proof"
            )
        if any(x in error_str for x in ["invalid signature", "signature verification", "bad signature"]):
            return self._create_analyzed_error(
                ErrorCategory.INVALID_SIGNATURE, error, RecoveryAction.SKIP_WALLET, False, 0.94
            )
        return None

    def _rule_network_and_connection(self, error: Exception, context: Dict) -> Optional[AnalyzedError]:
        error_str = _normalize_error_text(error)
        if any(x in error_str for x in ["connection", "network", "disconnect", "timeout", "unreachable"]):
            return self._create_analyzed_error(
                ErrorCategory.NETWORK_DISCONNECT, error, RecoveryAction.SWITCH_RPC, True, 0.88,
                wait_seconds=0.5
            )
        return None

    def _rule_fallback_unknown(self, error: Exception, context: Dict) -> AnalyzedError:
        return self._create_analyzed_error(
            ErrorCategory.UNKNOWN, error, RecoveryAction.RETRY_BACKOFF, True, 0.4,
            wait_seconds=2.0, user_message="Unknown error - conservative retry"
        )

    # ============================================================
    # HELPERS + METRICS + SERIALIZATION
    # ============================================================

    def _create_analyzed_error(
        self,
        category: ErrorCategory,
        error: Exception,
        action: RecoveryAction,
        retryable: bool,
        confidence: float,
        wait_seconds: float = 0.0,
        user_message: str = "",
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> AnalyzedError:
        return AnalyzedError(
            category=category,
            original_exception=error,
            suggested_action=action,
            retryable=retryable,
            wait_seconds=wait_seconds,
            confidence=confidence,
            user_message=user_message or category.value.replace("_", " ").title(),
            extra_info=extra_info or {},
        )

    def get_metrics(self) -> Dict[str, int]:
        """Return error count per category. Useful for monitoring & agent dashboards."""
        with self._metrics_lock:
            return {cat.value: count for cat, count in self.error_counts.items()}

    def reset_metrics(self) -> None:
        """Reset all counters (useful between mint sessions)."""
        with self._metrics_lock:
            self.error_counts = {cat: 0 for cat in ErrorCategory}

    @staticmethod
    def analyzed_to_dict(analyzed: AnalyzedError) -> Dict[str, Any]:
        """
        Convert AnalyzedError to clean dict.
        Perfect for Hermes agent reasoning, logging, or API response.
        """
        return {
            "category": analyzed.category.value,
            "retryable": analyzed.retryable,
            "suggested_action": analyzed.suggested_action.value,
            "wait_seconds": analyzed.wait_seconds,
            "confidence": round(analyzed.confidence, 2),
            "user_message": analyzed.user_message,
            "extra_info": analyzed.extra_info,
        }


if __name__ == "__main__":
    # Quick standalone test
    logging.basicConfig(level=logging.DEBUG)
    analyzer = ErrorAnalyzer()
    try:
        raise Exception("nonce too low")
    except Exception as e:
        result = analyzer.analyze(e)
        print(ErrorAnalyzer.analyzed_to_dict(result))
        print("Metrics:", analyzer.get_metrics())
