#!/usr/bin/env python3
"""
MintExecutor v1.0 (Phase 3)
============================
Core transaction execution + recovery loop for SeaDrop / NFT mints.

Features:
- Dry-run mode (eth_call simulation, no on-chain broadcast)
- Full mint with automatic recovery using ErrorAnalyzer + RecoveryExecutor
- Uses GasManager, RPCManager, WalletManager
- Production safety: gas buffer, nonce management, receipt waiting, structured results
- Max attempts + permanent error early exit

Intended to be used via SeaDropMintSkill.dry_run_mint() and start_mint_session()
"""

import logging
import time
from typing import Any, Dict, Optional, Union

from eth_account import Account
from hexbytes import HexBytes
from web3 import Web3
from web3.types import TxParams, TxReceipt
from web3.exceptions import TransactionNotFound

from .error_analyzer import ErrorAnalyzer, AnalyzedError, RecoveryAction, ErrorCategory
from .gas_manager import GasManager
from .recovery_executor import RecoveryExecutor
from .rpc_manager import RPCManager
from .wallet_manager import WalletManager


class MintResult:
    """Structured result for agent / logging."""

    def __init__(self, success: bool, **kwargs):
        self.success = success
        self.__dict__.update(kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


class PreparedMint:
    """A transaction signed ahead of time, ready to broadcast.

    The point is to move everything expensive off the hot path. A normal mint()
    does, in order: fetch nonce -> estimate gas -> read baseFee -> sign -> send.
    That is three RPC round trips before a single byte hits the wire, which at a
    contested drop is the difference between block N and block N+2.

    prepare_mint() does all of it in advance; fire_prepared() is one call.
    """

    __slots__ = ("raw_transaction", "nonce", "wallet_index", "chain", "w3",
                 "gas_info", "gas_limit", "value", "prepared_at", "tx")

    def __init__(self, raw_transaction, nonce, wallet_index, chain, w3,
                 gas_info, gas_limit, value, prepared_at, tx):
        self.raw_transaction = raw_transaction
        self.nonce = nonce
        self.wallet_index = wallet_index
        self.chain = chain
        self.w3 = w3
        self.gas_info = gas_info
        self.gas_limit = gas_limit
        self.value = value
        self.prepared_at = prepared_at
        self.tx = tx

    def summary(self) -> Dict[str, Any]:
        return {
            "wallet_index": self.wallet_index,
            "nonce": self.nonce,
            "gas_limit": self.gas_limit,
            "value": self.value,
            "fee": {k: v for k, v in self.gas_info.items()},
            "prepared_at": self.prepared_at,
        }


class MintExecutor:
    """
    Production-ready mint transaction orchestrator.
    Composable with existing Phase 2 managers.
    """

    def __init__(
        self,
        gas_manager: GasManager,
        rpc_manager: RPCManager,
        wallet_manager: Optional[WalletManager] = None,
        error_analyzer: Optional[ErrorAnalyzer] = None,
        recovery_executor: Optional[RecoveryExecutor] = None,
    ):
        self.gas_manager = gas_manager
        self.rpc_manager = rpc_manager
        self.wallet_manager = wallet_manager
        self.error_analyzer = error_analyzer or ErrorAnalyzer()
        self.recovery_executor = recovery_executor or RecoveryExecutor(rpc_manager, wallet_manager)
        self.logger = logging.getLogger(__name__)

    # ============================================================
    # DRY RUN (safe simulation)
    # ============================================================
    def dry_run_mint(
        self,
        chain: str,
        contract_address: str,
        calldata: Union[bytes, str],
        value: int = 0,
        wallet_index: int = 0,
        gas_limit: Optional[int] = None,
        gas_price_overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Simulate mint without broadcasting.
        Returns gas estimate + simulation result or revert reason.
        """
        w3 = self.rpc_manager.get_web3(chain)
        account = self._get_account(wallet_index)
        to = Web3.to_checksum_address(contract_address)

        tx: TxParams = {
            "from": account.address,
            "to": to,
            "value": value,
            "data": HexBytes(calldata),
            "nonce": self.wallet_manager.get_nonce(w3, account.address) if self.wallet_manager else w3.eth.get_transaction_count(account.address),
            # BUG#1: chainId is required for eth_account to sign typed
            # transactions (EIP-1559 type 2) and provides replay protection.
            # Without it, sign_transaction raises on eth-account >= 0.13.
            "chainId": w3.eth.chain_id,
        }

        try:
            if gas_limit is None:
                gas_limit = self.gas_manager.estimate_gas_with_buffer(w3, tx)
            tx["gas"] = gas_limit

            gas_info = self._merge_gas_fields(
                w3,
                self.gas_manager.get_current_gas_price(w3, use_eip1559=True),
                gas_price_overrides,
            )
            tx.update(gas_info)

            # Dry run via eth_call
            result = w3.eth.call(tx)
            return {
                "success": True,
                "mode": "dry_run",
                "gas_limit": gas_limit,
                "gas_price_info": gas_info,
                "simulation_result": result.hex() if result else "0x",
                "would_revert": False,
            }
        except Exception as e:
            analyzed = self.error_analyzer.analyze(e)
            return {
                "success": False,
                "mode": "dry_run",
                "error": ErrorAnalyzer.analyzed_to_dict(analyzed),
                "would_revert": True,
            }

    # ============================================================
    # REAL MINT with recovery loop
    # ============================================================
    def mint(
        self,
        chain: str,
        contract_address: str,
        calldata: Union[bytes, str],
        value: int = 0,
        wallet_index: int = 0,
        gas_limit: Optional[int] = None,
        gas_price_overrides: Optional[Dict[str, Any]] = None,
        max_attempts: int = 3,
        wait_for_receipt: bool = True,
        receipt_timeout: int = 60,  # BUG#18: lowered from 180 — 3 min is too
                                    # long for a hot mint; 60s is enough for
                                    # most L2s, and replacement kicks in faster
        gas_bump_pct: float = 0.15,
        max_start_wait_attempts: int = 60,
    ) -> Dict[str, Any]:
        """
        Execute mint with automatic error recovery.
        Returns structured MintResult-like dict.

        gas_bump_pct: minimum fractional gas increase applied per replacement
        attempt (INCREASE_GAS recovery, or resubmitting a still-pending tx after
        a receipt-wait timeout). Compounds per attempt; clamped to
        GasManager.config.max_gas_price_gwei via _apply_gas_bump.

        max_start_wait_attempts: separate, larger budget for MINT_NOT_STARTED
        specifically (polled every ~5s per ErrorAnalyzer's wait_seconds). Kept
        apart from max_attempts so "drop hasn't opened yet" doesn't burn the
        same tight budget meant for genuine RPC/nonce/gas hiccups — default
        60 * 5s ≈ 5 minutes of polling before giving up.
        """
        w3 = self.rpc_manager.get_web3(chain)
        account = self._get_account(wallet_index)
        to = Web3.to_checksum_address(contract_address)
        address = account.address
        # BUG#1: cache chain_id once — avoids repeated RPC calls and ensures
        # every tx (including replacements) includes it for signing + replay
        # protection.
        chain_id = w3.eth.chain_id

        last_analyzed: Optional[AnalyzedError] = None
        attempt = 0

        # Tracks a tx that was already broadcast in a prior attempt. Needed so a
        # receipt-wait timeout (BUG#2) triggers a same-nonce replacement instead
        # of silently broadcasting a second, independently-nonced transaction
        # while the first might still land (double gas spend / double mint).
        pending_tx_hash: Optional[HexBytes] = None
        pending_nonce: Optional[int] = None
        bump_multiplier = 1.0
        start_wait_attempts = 0
        # BUG#26: sticky flag instead of re-checking only the immediately
        # preceding error. Previously, once `attempt` exceeded max_attempts
        # (happens ~15s into MINT_NOT_STARTED polling), the loop's only
        # remaining continuation path required the LAST error specifically
        # to be MINT_NOT_STARTED — so a single interleaved transient error
        # (RPC timeout/429/connection blip, common on a hammered public RPC
        # during a hot mint) killed the whole ~5min wait budget instantly.
        # Sticky: once a wait sequence starts, every subsequent attempt
        # (whatever its error) draws from start_wait_attempts instead of
        # silently ending the wait, while still hard-capped so it can't
        # spin forever if the transient errors themselves never let up.
        mint_not_started_seen = False
        nonce_override: Optional[int] = None
        # FIX C3: the fee set used by the most recent broadcast attempt, so an
        # INCREASE_GAS recovery can tell "bump it" from "already at the cap".
        last_gas_info: Optional[Dict[str, Any]] = None
        gas_cap_reached = False

        while attempt < max_attempts or (
            mint_not_started_seen and start_wait_attempts < max_start_wait_attempts
        ):
            attempt += 1
            if last_analyzed is not None and last_analyzed.category == ErrorCategory.MINT_NOT_STARTED:
                mint_not_started_seen = True
            if mint_not_started_seen:
                start_wait_attempts += 1
            context = {
                "chain": chain,
                "address": address,
                "w3": w3,
                # BUG#25: was self.rpc_manager.get_last_url(chain) — a value
                # shared across ALL wallet threads for this chain. Under
                # start_mint_session(parallel=True) (default), concurrent
                # wallets overwrite each other's "last URL", so a wallet's
                # SWITCH_RPC could mark_failure()/exclude the WRONG endpoint
                # and silently fail to steer away from the one that's
                # actually broken for IT. w3.provider.endpoint_uri is
                # per-instance — each thread holds its own w3 — so this is
                # inherently thread-safe and always reflects what THIS call
                # is actually using.
                "rpc_url": w3.provider.endpoint_uri,
                "attempt": attempt,
            }

            try:
                if pending_tx_hash is not None:
                    # A previous attempt's tx is still out there — check it
                    # before doing anything else. Never fire a second tx with
                    # a new nonce while this one might still confirm.
                    try:
                        receipt = w3.eth.get_transaction_receipt(pending_tx_hash)
                        if receipt.get("status") == 0:
                            # Mined but REVERTED on-chain. This nonce is spent —
                            # do not replace it in place (that would just retry
                            # the same nonce, which is not what's needed here).
                            # Route through the normal error/recovery path so
                            # SKIP_WALLET / retry decisions stay centralized,
                            # then fall through to fetch a genuinely fresh nonce.
                            last_analyzed = self.error_analyzer.analyze(
                                Exception(
                                    f"tx {pending_tx_hash.hex()} reverted on-chain "
                                    f"(status=0, gasUsed={receipt.get('gasUsed')})"
                                ),
                                context,
                            )
                            self.logger.warning(
                                f"Pending tx {pending_tx_hash.hex()} confirmed but reverted "
                                f"(status=0) — treating as failed attempt, not success"
                            )
                            pending_tx_hash = None
                            pending_nonce = None
                            bump_multiplier = 1.0
                            if not last_analyzed.retryable or last_analyzed.suggested_action in (
                                RecoveryAction.SKIP_WALLET, RecoveryAction.ABORT_WALLET
                            ):
                                break
                            continue
                        return {
                            "success": True,
                            "mode": "live",
                            "attempts": attempt,
                            "tx_hash": pending_tx_hash.hex(),
                            "receipt": self._jsonable(dict(receipt)),
                            "gas_used": receipt.get("gasUsed"),
                        }
                    except TransactionNotFound:
                        pass  # still pending -> replace below, same nonce
                    nonce = pending_nonce
                    bump_multiplier *= (1 + gas_bump_pct)
                elif nonce_override is not None:
                    # Bug fix: previously RecoveryExecutor's REFRESH_NONCE result
                    # (recovery_result["new_nonce"]) was computed but never read,
                    # so a stale-nonce retry with pending_tx_hash already set
                    # would keep reusing the same bad nonce until max_attempts
                    # ran out. Consume it directly here instead of re-fetching.
                    nonce = nonce_override
                    nonce_override = None
                else:
                    nonce = (
                        self.wallet_manager.get_nonce(w3, address)
                        if self.wallet_manager
                        else w3.eth.get_transaction_count(address, "pending")
                    )
                    # BUG#8: if we're starting truly fresh (no pending tx, no
                    # nonce override, and the previous error was NOT a gas
                    # issue), reset the gas bump multiplier. A bump from an
                    # earlier INCREASE_GAS error that's now resolved should
                    # not bleed into this clean attempt and waste gas.
                    # However, if the previous error suggested INCREASE_GAS
                    # (e.g. "replacement underpriced" on the broadcast itself,
                    # before a tx_hash was ever obtained), we must keep the bump
                    # so the next broadcast actually raises the price.
                    prev_was_gas = (
                        last_analyzed is not None
                        and last_analyzed.suggested_action == RecoveryAction.INCREASE_GAS
                    )
                    if pending_tx_hash is None and nonce_override is None and not prev_was_gas:
                        bump_multiplier = 1.0

                tx: TxParams = {
                    "from": address,
                    "to": to,
                    "value": value,
                    "data": HexBytes(calldata),
                    "nonce": nonce,
                    # BUG#1: chainId required for typed tx signing + replay protection
                    "chainId": chain_id,
                }

                if gas_limit is None:
                    gas_limit = self.gas_manager.estimate_gas_with_buffer(w3, tx)
                tx["gas"] = gas_limit

                gas_info = self._merge_gas_fields(
                    w3,
                    self.gas_manager.get_current_gas_price(w3, use_eip1559=True),
                    gas_price_overrides,
                )
                if bump_multiplier > 1.0:
                    # BUG#1 fix: INCREASE_GAS / same-nonce replacement actually
                    # raises the price now, instead of being silently dropped.
                    gas_info = self._apply_gas_bump(w3, gas_info, bump_multiplier)
                last_gas_info = gas_info
                tx.update(gas_info)

                # Sign & send
                signed = account.sign_transaction(tx)
                tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
                pending_tx_hash, pending_nonce = tx_hash, nonce
                self.logger.info(f"Mint tx sent (attempt {attempt}): {tx_hash.hex()}")

                receipt: Optional[TxReceipt] = None
                if wait_for_receipt:
                    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=receipt_timeout)
                    if receipt.get("status") == 0:
                        # Mined but reverted on-chain: gas was spent, mint did
                        # NOT happen. Must not be reported as success.
                        self.logger.warning(
                            f"Tx {tx_hash.hex()} confirmed but reverted (status=0) — "
                            f"reporting as failure, not success"
                        )
                        return {
                            "success": False,
                            "mode": "live",
                            "attempts": attempt,
                            "tx_hash": tx_hash.hex(),
                            "receipt": self._jsonable(dict(receipt)),
                            "gas_used": receipt.get("gasUsed"),
                            "error": {
                                "category": "contract_revert",
                                "user_message": "Transaction mined but reverted on-chain (status=0)",
                            },
                        }

                return {
                    "success": True,
                    "mode": "live",
                    "attempts": attempt,
                    "tx_hash": tx_hash.hex(),
                    "receipt": self._jsonable(dict(receipt)) if receipt else None,
                    "gas_used": receipt.get("gasUsed") if receipt else None,
                }

            except Exception as e:
                last_analyzed = self.error_analyzer.analyze(e, context)
                self.logger.warning(f"Mint attempt {attempt} failed: {last_analyzed.category.value} - {last_analyzed.user_message}")

                if not last_analyzed.retryable or last_analyzed.suggested_action in (RecoveryAction.SKIP_WALLET, RecoveryAction.ABORT_WALLET):
                    break

                # Execute recovery
                recovery_result = self.recovery_executor.execute(last_analyzed, context)
                if recovery_result.get("new_web3"):
                    w3 = recovery_result["new_web3"]
                    context["w3"] = w3
                    # Different node = its "pending" view of our own tx may be
                    # stale; pending_tx_hash is preserved so next loop still
                    # verifies via get_transaction_receipt before resending.
                if recovery_result.get("new_nonce") is not None:
                    # NONCE_TOO_LOW on a resend means SOME tx already consumed
                    # pending_nonce. Before abandoning pending_tx_hash and firing
                    # a brand-new mint with a fresh nonce, confirm what actually
                    # happened to it — it may be OUR OWN original broadcast that
                    # just succeeded (RPC lag made it look "not found" earlier).
                    # Skipping this check risks a genuine double mint / double
                    # gas spend if we blindly move on.
                    if pending_tx_hash is not None:
                        try:
                            orig_receipt = w3.eth.get_transaction_receipt(pending_tx_hash)
                            if orig_receipt.get("status") == 1:
                                self.logger.info(
                                    f"nonce-too-low resend rejected because our own tx "
                                    f"{pending_tx_hash.hex()} already confirmed successfully"
                                )
                                return {
                                    "success": True,
                                    "mode": "live",
                                    "attempts": attempt,
                                    "tx_hash": pending_tx_hash.hex(),
                                    "receipt": self._jsonable(dict(orig_receipt)),
                                    "gas_used": orig_receipt.get("gasUsed"),
                                }
                            # status == 0: original reverted on-chain — nonce is
                            # genuinely spent on a failed tx, safe to move on.
                            self.logger.warning(
                                f"Original tx {pending_tx_hash.hex()} reverted "
                                f"(status=0); proceeding with fresh nonce"
                            )
                        except TransactionNotFound:
                            # Consumed by something we can't see (external tx on
                            # this wallet, or not yet propagated to this node).
                            # This is anomalous for a bot-only wallet — log loudly
                            # rather than silently discarding the tx hash.
                            self.logger.error(
                                f"nonce too low for tracked tx {pending_tx_hash.hex()} "
                                f"but it was not found on-chain — nonce may have been "
                                f"consumed by a transaction outside this bot; proceeding "
                                f"with a fresh nonce, but verify {pending_tx_hash.hex()} "
                                f"manually"
                            )
                    # Start clean with the fresh nonce instead of retrying the same
                    # stale one until max_attempts runs out.
                    nonce_override = recovery_result["new_nonce"]
                    pending_tx_hash = None
                    pending_nonce = None
                    bump_multiplier = 1.0
                if recovery_result.get("increase_gas"):
                    if self._at_gas_cap(w3, last_gas_info):
                        # FIX C3: bumping is a no-op at the cap, so retrying can
                        # only reproduce the same 'underpriced' rejection. Stop
                        # and say so, rather than burning the attempt budget.
                        self.logger.error(
                            f"Gas already at the configured cap "
                            f"({self.gas_manager.config.max_gas_price_gwei} gwei) but the node "
                            f"still rejects the fee as too low — aborting instead of looping. "
                            f"Raise MAX_GAS_PRICE_GWEI to compete for this mint."
                        )
                        gas_cap_reached = True
                        break
                    bump_multiplier = max(bump_multiplier, 1.0) * (1 + gas_bump_pct)
                if recovery_result.get("skip_wallet"):
                    break

                # FIX C2: back off before the next attempt unless recovery
                # already slept. The old guard (`wait_seconds == 0`) was checking
                # the wrong thing: RecoveryExecutor only sleeps for RETRY_BACKOFF
                # and WAIT_UNTIL_START, so for SWITCH_RPC / REFRESH_NONCE /
                # INCREASE_GAS the analyzer's wait_seconds (0.5 / 0.3 / 0.8) was
                # non-zero — which suppressed this sleep — yet nobody had
                # actually waited. Result: retries fired ~0.2ms apart, hammering
                # an RPC that had just rate-limited us.
                will_retry = attempt < max_attempts or (
                    mint_not_started_seen and start_wait_attempts < max_start_wait_attempts
                )
                if will_retry and not recovery_result.get("slept"):
                    time.sleep(min(max(last_analyzed.wait_seconds, 0.5), 5.0))

        # Final failure
        final_error = ErrorAnalyzer.analyzed_to_dict(last_analyzed) if last_analyzed else {"category": "unknown"}
        result = {
            "success": False,
            "mode": "live",
            "attempts": attempt,
            "error": final_error,
            "last_tx_hash": pending_tx_hash.hex() if pending_tx_hash else None,
        }
        if gas_cap_reached:
            result["gas_cap_reached"] = True
            result["error"] = dict(final_error, user_message=(
                f"Fee pinned at the {self.gas_manager.config.max_gas_price_gwei} gwei cap but still "
                f"rejected as underpriced — raise MAX_GAS_PRICE_GWEI to compete"
            ))
        return result

    # ============================================================
    # PRE-SIGN FAST PATH
    # ============================================================
    def prepare_mint(
        self,
        chain: str,
        contract_address: str,
        calldata: Union[bytes, str],
        gas_limit: int,
        value: int = 0,
        wallet_index: int = 0,
        gas_price_overrides: Optional[Dict[str, Any]] = None,
        w3: Optional[Web3] = None,
    ) -> PreparedMint:
        """Build and sign a mint transaction now, to broadcast later.

        `gas_limit` is REQUIRED and never estimated here: the whole reason to
        prepare early is that the drop is not open yet, and eth_estimateGas
        would revert with NotActive. Use SeaDropReader.resolve_gas_limit().

        The nonce is captured at prepare time. If anything else spends from this
        wallet before the tx fires, the broadcast comes back "nonce too low" —
        fire_prepared() reports that as recoverable so the caller can fall back
        to the full mint() loop.
        """
        w3 = w3 or self.rpc_manager.get_web3(chain)
        account = self._get_account(wallet_index)
        address = account.address

        nonce = (
            self.wallet_manager.get_nonce(w3, address)
            if self.wallet_manager
            else w3.eth.get_transaction_count(address, "pending")
        )

        gas_info = self._merge_gas_fields(
            w3,
            self.gas_manager.get_current_gas_price(w3, use_eip1559=True),
            gas_price_overrides,
        )

        tx: TxParams = {
            "from": address,
            "to": Web3.to_checksum_address(contract_address),
            "value": value,
            "data": HexBytes(calldata),
            "nonce": nonce,
            "chainId": w3.eth.chain_id,
            "gas": gas_limit,
        }
        tx.update(gas_info)

        signed = account.sign_transaction(tx)
        self.logger.info(
            f"Prepared mint for wallet {wallet_index}: nonce={nonce}, "
            f"gas={gas_limit}, value={value}"
        )
        return PreparedMint(
            raw_transaction=signed.raw_transaction,
            nonce=nonce,
            wallet_index=wallet_index,
            chain=chain,
            w3=w3,
            gas_info=gas_info,
            gas_limit=gas_limit,
            value=value,
            prepared_at=time.time(),
            tx=tx,
        )

    def fire_prepared(
        self,
        prepared: PreparedMint,
        wait_for_receipt: bool = True,
        receipt_timeout: int = 60,
    ) -> Dict[str, Any]:
        """Broadcast a pre-signed transaction. One RPC call on the hot path.

        Never retries and never rebuilds — a bump or a nonce change needs a
        different signature, which is by definition not this object's job. On a
        recoverable failure it sets `fallback_recommended`, and the caller runs
        the normal mint() loop for that wallet.
        """
        w3 = prepared.w3
        try:
            tx_hash = w3.eth.send_raw_transaction(prepared.raw_transaction)
        except Exception as e:
            analyzed = self.error_analyzer.analyze(e, {"chain": prepared.chain})
            self.logger.warning(
                f"Pre-signed broadcast failed for wallet {prepared.wallet_index}: "
                f"{analyzed.category.value}"
            )
            return {
                "success": False,
                "mode": "presigned",
                "wallet_index": prepared.wallet_index,
                "error": ErrorAnalyzer.analyzed_to_dict(analyzed),
                # A permanent verdict means rebuilding won't help either.
                "fallback_recommended": analyzed.retryable,
            }

        self.logger.info(
            f"Pre-signed mint broadcast (wallet {prepared.wallet_index}): {tx_hash.hex()}"
        )
        if not wait_for_receipt:
            return {
                "success": True, "mode": "presigned", "pending": True,
                "wallet_index": prepared.wallet_index, "tx_hash": tx_hash.hex(),
            }

        try:
            receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=receipt_timeout)
        except Exception as e:
            analyzed = self.error_analyzer.analyze(e, {"chain": prepared.chain})
            return {
                "success": False,
                "mode": "presigned",
                "wallet_index": prepared.wallet_index,
                "tx_hash": tx_hash.hex(),
                "error": ErrorAnalyzer.analyzed_to_dict(analyzed),
                # The tx is on the wire; a fallback mint() will find it via
                # its pending-tx check rather than double-spending the nonce.
                "fallback_recommended": True,
            }

        succeeded = receipt.get("status") == 1
        if not succeeded:
            self.logger.warning(
                f"Pre-signed tx {tx_hash.hex()} mined but reverted (status=0)"
            )
        return {
            "success": succeeded,
            "mode": "presigned",
            "wallet_index": prepared.wallet_index,
            "tx_hash": tx_hash.hex(),
            "receipt": self._jsonable(dict(receipt)),
            "gas_used": receipt.get("gasUsed"),
            # Mined-and-reverted is final: the nonce is spent on a failed tx.
            "fallback_recommended": False,
            **({} if succeeded else {"error": {
                "category": "contract_revert",
                "user_message": "Transaction mined but reverted on-chain (status=0)",
            }}),
        }

    def _merge_gas_fields(
        self, w3: Web3, gas_info: Dict[str, Any], overrides: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """FIX C1: produce a fee set that is EIP-1559 XOR legacy, never both.

        `gas_price_overrides` used to be blind-`update()`d onto whatever
        GasManager returned. Override maxFeePerGas while GasManager had fallen
        back to legacy pricing (or vice versa) and the tx dict ended up carrying
        gasPrice AND maxFeePerGas — eth_account rejects that outright, and the
        resulting error surfaced as a generic UNKNOWN retry.

        Whichever fee model the override names wins; the other is dropped.
        """
        merged = dict(gas_info)
        if overrides:
            names_1559 = any(k in overrides for k in ("maxFeePerGas", "maxPriorityFeePerGas"))
            names_legacy = "gasPrice" in overrides
            if names_1559 and not names_legacy:
                merged.pop("gasPrice", None)
            elif names_legacy and not names_1559:
                merged.pop("maxFeePerGas", None)
                merged.pop("maxPriorityFeePerGas", None)
            merged.update(overrides)

        if "maxFeePerGas" in merged:
            if "gasPrice" in merged:
                # Only reachable if the caller's override named both.
                self.logger.warning(
                    "gas_price_overrides set both gasPrice and maxFeePerGas; "
                    "keeping EIP-1559 fields and dropping gasPrice"
                )
                merged.pop("gasPrice", None)
            if "maxPriorityFeePerGas" not in merged:
                # An override naming only maxFeePerGas on top of a legacy fee
                # set would otherwise produce an incomplete type-2 tx, which
                # eth_account rejects for the missing required field.
                priority = w3.to_wei(self.gas_manager.config.priority_fee_gwei, "gwei")
                merged["maxPriorityFeePerGas"] = min(priority, merged["maxFeePerGas"])
            merged["type"] = 2
        else:
            # Legacy: no "type" key at all (see GasManager._legacy_gas_price).
            merged.pop("maxPriorityFeePerGas", None)
            merged.pop("type", None)
        return merged

    def _at_gas_cap(self, w3: Web3, gas_info: Optional[Dict[str, Any]]) -> bool:
        """True when the fee is already pinned at max_gas_price_gwei.

        FIX C3: without this, an INCREASE_GAS recovery at the cap produced a
        replacement tx with an identical fee, the node rejected it as
        'replacement underpriced', which mapped back to INCREASE_GAS... looping
        until max_attempts with no possible progress.
        """
        if not gas_info:
            return False
        cap_wei = w3.to_wei(self.gas_manager.config.max_gas_price_gwei, "gwei")
        current = gas_info.get("maxFeePerGas", gas_info.get("gasPrice"))
        return current is not None and current >= cap_wei

    @staticmethod
    def _jsonable(value: Any) -> Any:
        """FIX C4: receipts contain HexBytes/AttributeDict, so the returned dict
        blew up on json.dumps in the agent layer. Convert bytes to hex strings
        recursively."""
        if isinstance(value, (bytes, bytearray)):
            return "0x" + bytes(value).hex()
        if isinstance(value, dict):
            return {k: MintExecutor._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [MintExecutor._jsonable(v) for v in value]
        return value

    def _apply_gas_bump(self, w3: Web3, gas_info: Dict[str, Any], multiplier: float) -> Dict[str, Any]:
        """Bump gas price for a same-nonce replacement tx, re-clamped to
        GasManager's max_gas_price_gwei so a bump can't blow through the
        configured safety cap."""
        cap_wei = w3.to_wei(self.gas_manager.config.max_gas_price_gwei, "gwei")
        bumped = dict(gas_info)
        # Keyed on the presence of maxFeePerGas rather than type == 2: legacy
        # fee dicts no longer carry a "type" key at all.
        if "maxFeePerGas" in gas_info:
            bumped["maxFeePerGas"] = min(int(gas_info["maxFeePerGas"] * multiplier), cap_wei)
            bumped["maxPriorityFeePerGas"] = min(
                int(gas_info.get("maxPriorityFeePerGas", 0) * multiplier), bumped["maxFeePerGas"]
            )
        else:
            bumped["gasPrice"] = min(int(gas_info["gasPrice"] * multiplier), cap_wei)
        return bumped

    def _get_account(self, index: int) -> Account:
        if not self.wallet_manager:
            raise RuntimeError("WalletManager not loaded. Cannot sign transactions.")
        return self.wallet_manager.get_account(index)
