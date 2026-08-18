#!/usr/bin/env python3
"""
SeaDrop Mint Skill for Hermes Agent (Phase 3)
=============================================
Production-grade NFT mint automation with dry-run, live mint, and auto-recovery.
Includes: ErrorAnalyzer + GasManager + RPCManager + WalletManager + RecoveryExecutor + MintExecutor.
"""

from typing import Any, Dict, Optional, Union, List
import logging
import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

from .error_analyzer import ErrorAnalyzer, AnalyzedError
from .gas_manager import GasManager, GasConfig
from .rpc_manager import RPCManager, RPCConfig
from .wallet_manager import WalletManager, WalletConfig
from .recovery_executor import RecoveryExecutor
from .mint_executor import MintExecutor
from .seadrop_state import (
    SeaDropReader,
    SEADROP_ADDRESS,
    OPENSEA_FEE_RECIPIENT,
)

# BUG#11: single load_dotenv at module level (was duplicated in wallet_manager
# and seadrop_skill). Called here once — the skill's own __init__ is the
# authoritative entry point.
_SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_SKILL_DIR, ".env"))
logger = logging.getLogger(__name__)


class SeaDropMintSkill:
    """
    Hermes Skill entrypoint for SeaDrop NFT mint automation.

    Phase 3:
    - RecoveryExecutor: executes recovery actions from ErrorAnalyzer
    - MintExecutor: dry-run + live mint with automatic recovery loop
    - Full integration of all Phase 2 managers
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 gas_config: Optional[GasConfig] = None,
                 rpc_config: Optional[RPCConfig] = None,
                 load_wallets: bool = True):
        """
        Args:
            config: Optional dict for future extensions
            gas_config: Optional GasConfig to override from_env() (makes GasManager fully configurable)
            rpc_config: Optional RPCConfig to override from_env()
            load_wallets: If True (default), load from PRIVATE_KEYS env.
                          Set False when you only need RPC/Gas/ErrorAnalyzer for testing.
        """
        self.config = config or {}
        self.error_analyzer = ErrorAnalyzer()

        # Phase 2: load from .env using from_env() helpers, or accept injected config
        self.gas_manager = GasManager(gas_config) if gas_config else GasManager.from_env()
        self.rpc_manager = RPCManager(rpc_config) if rpc_config else RPCManager.from_env()

        # Wallet is optional for flexibility (testing / partial usage)
        self.wallet_manager = None
        if load_wallets:
            try:
                self.wallet_manager = WalletManager(
                    WalletConfig(max_wallets=5, require_env=True)
                )
                wallet_count = self.wallet_manager.get_wallet_count()
            except Exception as e:
                logger.warning(f"WalletManager init skipped/failed: {e}")
                self.wallet_manager = None
                wallet_count = 0
        else:
            wallet_count = 0

        # On-chain drop reader + calldata builder. Addresses are overridable
        # per chain via env, since a non-canonical SeaDrop deployment (or a
        # drop with its own allowed fee recipient) is possible.
        self.seadrop = SeaDropReader(
            seadrop_address=os.getenv("SEADROP_ADDRESS", SEADROP_ADDRESS),
            fee_recipient=os.getenv("FEE_RECIPIENT", OPENSEA_FEE_RECIPIENT),
        )

        # Phase 3: Wire executors
        self.recovery_executor = RecoveryExecutor(self.rpc_manager, self.wallet_manager)
        self.mint_executor = MintExecutor(
            self.gas_manager,
            self.rpc_manager,
            self.wallet_manager,
            self.error_analyzer,
            self.recovery_executor,
        )

        logger.info(
            f"SeaDropMintSkill (Phase 3) initialized. "
            f"Wallets: {wallet_count} | RPC chains: {list(self.rpc_manager.config.rpc_urls.keys())}"
        )

    def analyze_error(
        self, error: Exception, context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Analyze any exception from web3 / mint call.
        Returns structured dict ready for Hermes agent reasoning or logging.
        """
        analyzed = self.error_analyzer.analyze(error, context)
        return ErrorAnalyzer.analyzed_to_dict(analyzed)

    def get_error_metrics(self) -> Dict[str, int]:
        """Get running count of error categories (useful for monitoring)."""
        return self.error_analyzer.get_metrics()

    def reset_metrics(self) -> None:
        """Reset error counters between sessions."""
        self.error_analyzer.reset_metrics()

    # ============================================================
    # Phase 2 Convenience Properties (safe when wallet_manager is None)
    # ============================================================
    @property
    def wallets(self):
        return self.wallet_manager.wallets if self.wallet_manager else []

    @property
    def addresses(self):
        return self.wallet_manager.addresses if self.wallet_manager else []

    def get_web3(self, chain: str = "eth"):
        """Get healthy Web3 instance for chain (uses circuit breaker)."""
        return self.rpc_manager.get_web3(chain)

    def get_gas_price(self, w3, use_eip1559: bool = True):
        """Get current gas price info (EIP-1559 or legacy) with safety caps."""
        return self.gas_manager.get_current_gas_price(w3, use_eip1559)

    # ============================================================
    # ON-CHAIN STATE + HIGH-LEVEL PUBLIC MINT
    # ============================================================
    def preflight(
        self,
        chain: str,
        nft_contract: str,
        wallet_index: int = 0,
        quantity: int = 1,
        clamp_quantity: bool = True,
    ) -> Dict[str, Any]:
        """Read the drop's on-chain config and say whether a mint would work.

        Costs nothing and touches no wallet. Run it well before the drop opens:
        it returns the exact mintPrice-derived `value`, the real startTime, and
        the remaining supply — all things the bot previously only learned by
        spending gas on a reverting transaction.
        """
        w3 = self.get_web3(chain)
        if not self.wallet_manager:
            raise RuntimeError("WalletManager not loaded — cannot preflight a wallet.")
        minter = self.wallet_manager.get_account(wallet_index).address
        return self.seadrop.preflight(
            w3, nft_contract, minter, quantity, clamp_quantity=clamp_quantity
        ).to_dict()

    def mint_public(
        self,
        chain: str,
        nft_contract: str,
        quantity: int = 1,
        wallet_indices: Optional[list] = None,
        wait_until_start: bool = True,
        max_wait_seconds: int = 3600,
        lead_seconds: int = 2,
        clamp_quantity: bool = True,
        dry_run_first: bool = True,
        # Sign every wallet's tx during the wait so the hot path is a single
        # send_raw_transaction. Only applies when we're waiting for startTime.
        presign: bool = True,
        **session_kwargs,
    ) -> Dict[str, Any]:
        """Public SeaDrop mint, driven by on-chain state.

        You pass the token contract and a quantity; calldata, the `to` address
        and `value` are all derived. Every wallet gets its OWN preflight, so a
        wallet that has already used part of its allowance mints the amount it
        can actually mint instead of reverting on a shared guess.

        lead_seconds: submit this many seconds before startTime, so the tx is
        already in the mempool when the stage opens rather than being built
        after it.
        """
        w3 = self.get_web3(chain)
        if not self.wallet_manager:
            raise RuntimeError("WalletManager not loaded — cannot mint.")

        if wallet_indices is None:
            wallet_indices = list(range(self.wallet_manager.get_wallet_count()))

        # --- per-wallet preflight ------------------------------------------
        overrides: Dict[int, Dict[str, Any]] = {}
        preflights: Dict[int, Dict[str, Any]] = {}
        waits: List[int] = []

        for idx in wallet_indices:
            minter = self.wallet_manager.get_account(idx).address
            pre = self.seadrop.preflight(
                w3, nft_contract, minter, quantity, clamp_quantity=clamp_quantity
            )
            preflights[idx] = pre.to_dict()

            if pre.action == "wait":
                waits.append(pre.seconds_until_start)
                # A stage that hasn't opened is still worth queueing for, so we
                # keep the wallet — quantity/value come from the drop config,
                # which doesn't change when the clock does.
                drop = pre.drop or {}
                qty = min(quantity, drop.get("max_total_mintable_by_wallet", quantity))
                overrides[idx] = {
                    "contract_address": self.seadrop.seadrop_address,
                    "calldata": self.seadrop.build_mint_public_calldata(
                        w3, nft_contract, qty
                    ),
                    "value": drop.get("mint_price", 0) * qty,
                    "_quantity": qty,
                }
            elif pre.ok:
                overrides[idx] = {
                    "contract_address": self.seadrop.seadrop_address,
                    "calldata": self.seadrop.build_mint_public_calldata(
                        w3, nft_contract, pre.quantity
                    ),
                    "value": pre.value_wei,
                    "_quantity": pre.quantity,
                }
            else:
                logger.warning(f"Wallet {idx} skipped by preflight: {pre.reason}")

        mintable = [idx for idx in wallet_indices if idx in overrides]
        if not mintable:
            return {
                "session_success": False,
                "success_count": 0,
                "fail_count": len(wallet_indices),
                "wallets_processed": 0,
                "aborted_by_preflight": True,
                "preflight": preflights,
            }

        # --- gas limit, resolved BEFORE the clock matters -------------------
        # Without this, submitting ahead of startTime is impossible: mint()
        # would call eth_estimateGas, the stage isn't active, the simulation
        # reverts with NotActive, and nothing is ever broadcast.
        if "gas_limit" not in session_kwargs or session_kwargs["gas_limit"] is None:
            probe_idx = mintable[0]
            resolved, source = self.seadrop.resolve_gas_limit(
                w3,
                nft_contract,
                self.wallet_manager.get_account(probe_idx).address,
                quantity=overrides[probe_idx].get("_quantity", quantity),
                value_wei=overrides[probe_idx]["value"],
            )
            # A wallet touching this contract for the first time pays a cold
            # SSTORE the probe wallet may not, so pad on top.
            session_kwargs["gas_limit"] = int(resolved * 1.15)
            logger.info(
                f"Using gas_limit={session_kwargs['gas_limit']} (source={source})"
            )

        # --- wait for the stage to open ------------------------------------
        if waits and wait_until_start:
            delay = max(0, min(waits) - lead_seconds)
            if min(waits) > max_wait_seconds:
                return {
                    "session_success": False,
                    "success_count": 0,
                    "fail_count": len(mintable),
                    "wallets_processed": 0,
                    "aborted_by_preflight": True,
                    "preflight": preflights,
                    "reason": (
                        f"drop opens in {min(waits)}s, beyond max_wait_seconds="
                        f"{max_wait_seconds}"
                    ),
                }

            if presign:
                # Sign everything BEFORE the clock runs out, so the hot path is
                # one send_raw_transaction per wallet instead of
                # nonce -> estimate -> baseFee -> sign -> send.
                return self._presigned_session(
                    chain=chain,
                    mintable=mintable,
                    overrides=overrides,
                    preflights=preflights,
                    gas_limit=session_kwargs["gas_limit"],
                    delay=delay,
                    opens_in=min(waits),
                    max_workers=session_kwargs.get("max_workers", 5),
                    receipt_timeout=session_kwargs.get("receipt_timeout", 60),
                    session_kwargs=session_kwargs,
                )

            if delay:
                logger.info(f"Drop opens in {min(waits)}s — sleeping {delay}s before submit")
                time.sleep(delay)
            # Simulating a stage that is still closed just reports NotActive.
            dry_run_first = False

        # Any one wallet's params work for the shared-arg slots; per-wallet
        # values come from `overrides`.
        first = overrides[mintable[0]]
        return self.start_mint_session(
            chain=chain,
            contract_address=first["contract_address"],
            calldata=first["calldata"],
            value=first["value"],
            wallet_indices=mintable,
            dry_run_first=dry_run_first,
            wallet_overrides=overrides,
            **session_kwargs,
        )

    def _presigned_session(
        self,
        chain: str,
        mintable: list,
        overrides: Dict[int, Dict[str, Any]],
        preflights: Dict[int, Dict[str, Any]],
        gas_limit: int,
        delay: float,
        opens_in: int,
        max_workers: int,
        receipt_timeout: int,
        session_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Sign every wallet's tx during the wait, then fire them all at once.

        Wallets whose pre-signed broadcast fails recoverably (stale nonce,
        underpriced, RPC blip) fall back to the full mint() loop, which rebuilds
        and retries properly. A pre-signed tx cannot be bumped — changing the
        fee changes the signature — so falling back is the correct move rather
        than something to paper over.
        """
        prepared: Dict[int, Any] = {}
        prepare_failures: Dict[int, str] = {}

        for idx in mintable:
            ov = overrides[idx]
            try:
                prepared[idx] = self.mint_executor.prepare_mint(
                    chain=chain,
                    contract_address=ov["contract_address"],
                    calldata=ov["calldata"],
                    gas_limit=ov.get("gas_limit", gas_limit),
                    value=ov["value"],
                    wallet_index=idx,
                )
            except Exception as e:
                logger.error(f"Could not pre-sign for wallet {idx}: {e}")
                prepare_failures[idx] = str(e)

        logger.info(
            f"Pre-signed {len(prepared)}/{len(mintable)} wallet(s); "
            f"drop opens in {opens_in}s, firing in {delay}s"
        )
        if delay:
            time.sleep(delay)

        results: List[Dict[str, Any]] = []
        fallback_needed: List[int] = []

        def _fire(idx: int) -> Dict[str, Any]:
            return self.mint_executor.fire_prepared(
                prepared[idx], receipt_timeout=receipt_timeout
            )

        if len(prepared) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(prepared))) as pool:
                futures = {pool.submit(_fire, i): i for i in prepared}
                fired = [f.result() for f in as_completed(futures)]
        else:
            fired = [_fire(i) for i in prepared]

        for r in fired:
            idx = r["wallet_index"]
            if r.get("success"):
                results.append({"wallet_index": idx, "dry_run": None, "live": r})
            elif r.get("fallback_recommended"):
                fallback_needed.append(idx)
            else:
                results.append({"wallet_index": idx, "dry_run": None, "live": r})

        # --- fall back to the full loop for whoever needs it ----------------
        if fallback_needed:
            logger.info(f"Falling back to full mint loop for wallets {fallback_needed}")
            first = overrides[fallback_needed[0]]
            fallback_kwargs = dict(session_kwargs)
            fallback_kwargs.pop("gas_limit", None)
            retry = self.start_mint_session(
                chain=chain,
                contract_address=first["contract_address"],
                calldata=first["calldata"],
                value=first["value"],
                wallet_indices=fallback_needed,
                dry_run_first=False,
                wallet_overrides=overrides,
                gas_limit=gas_limit,
                **fallback_kwargs,
            )
            results.extend(retry.get("results", []))

        for idx, err in prepare_failures.items():
            results.append({"wallet_index": idx, "dry_run": None, "live": {
                "success": False, "error": {"category": "presign_failed", "message": err},
            }})

        results.sort(key=lambda r: r["wallet_index"])
        success_count = sum(1 for r in results if r.get("live", {}).get("success"))
        return {
            "session_success": success_count > 0,
            "success_count": success_count,
            "fail_count": len(results) - success_count,
            "wallets_processed": len(results),
            "presigned": len(prepared),
            "fell_back": fallback_needed,
            "results": results,
            "preflight": preflights,
        }

    # ============================================================
    # PHASE 3: Mint Execution + Dry Run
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
        Safe dry-run simulation of a mint transaction.
        Uses eth_call to check for reverts without spending gas.
        """
        return self.mint_executor.dry_run_mint(
            chain=chain,
            contract_address=contract_address,
            calldata=calldata,
            value=value,
            wallet_index=wallet_index,
            gas_limit=gas_limit,
            gas_price_overrides=gas_price_overrides,
        )

    def start_mint_session(
        self,
        chain: str,
        contract_address: str,
        calldata: Union[bytes, str],
        value: int = 0,
        wallet_indices: Optional[list] = None,
        gas_limit: Optional[int] = None,
        max_attempts_per_wallet: int = 3,
        dry_run_first: bool = True,
        # BUG#13: expose critical params that were previously hardcoded
        receipt_timeout: int = 60,
        gas_bump_pct: float = 0.15,
        max_start_wait_attempts: int = 60,
        # BUG#2: parallel mint for contested drops
        parallel: bool = True,
        max_workers: int = 5,
        # Per-wallet calldata/value, keyed by wallet index. Used by
        # mint_public() so each wallet can carry the quantity its own on-chain
        # allowance actually permits instead of one shared guess.
        wallet_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        High-level multi-wallet mint session with recovery.
        If dry_run_first=True, runs dry-run on first wallet before live attempts.
        Returns summary + per-wallet results.

        BUG#2: wallets now mint in parallel by default (ThreadPoolExecutor).
        Sequential mode is still available via parallel=False.
        BUG#3: each wallet is isolated — IndexError or any unexpected error
        on one wallet no longer crashes the entire session.
        BUG#15: dry-run runs once on the first wallet only, not per-wallet
        (calldata is the same — re-simulating wastes time).
        BUG#20: result now includes success_count / fail_count.
        """
        if wallet_indices is None:
            wallet_indices = list(range(self.wallet_manager.get_wallet_count())) if self.wallet_manager else [0]

        # BUG#15: dry-run once on first wallet only (calldata is the same
        # for all wallets — re-simulating per wallet wastes time in a hot mint)
        dry_run_result = None
        if dry_run_first and wallet_indices:
            try:
                dry_run_result = self.dry_run_mint(
                    chain, contract_address, calldata, value, wallet_indices[0], gas_limit
                )
                if not dry_run_result.get("success"):
                    # All wallets would hit the same revert — skip them all
                    results = [{"wallet_index": idx, "dry_run": dry_run_result, "live": None}
                               for idx in wallet_indices]
                    return {
                        "session_success": False,
                        "success_count": 0,
                        "fail_count": len(results),
                        "wallets_processed": len(results),
                        "results": results,
                        "dry_run_blocked": True,
                    }
                # BUG#23: reuse the dry-run's gas estimate for every wallet's
                # live mint instead of leaving gas_limit=None. Calldata (and
                # thus gas cost) is identical across wallets in a session, so
                # one estimate covers all of them — otherwise each of the N
                # parallel wallets independently fires its own eth_estimateGas
                # RPC call at the exact moment of a hot, contested mint.
                # BUG#27: the dry-run only simulates from wallet_indices[0].
                # Per-address mint-count/allowlist mappings mean a wallet
                # touching this contract for the first time pays a cold
                # SSTORE (zero->nonzero, ~20k+ gas) that wallet[0] may not
                # if it already has state there — GasManager's standard 25%
                # buffer isn't sized for that specific delta. Extra pad here
                # (on top of the standard buffer already baked into the
                # estimate) covers the gap instead of risking an avoidable
                # out-of-gas revert for whichever wallet turns out coldest.
                if gas_limit is None:
                    base_estimate = dry_run_result.get("gas_limit")
                    gas_limit = int(base_estimate * 1.15) if base_estimate else None
            except Exception as e:
                logger.warning(f"Dry-run pre-check failed: {e} — proceeding to live mint anyway")

        def _mint_single(idx: int) -> Dict[str, Any]:
            """Mint for a single wallet. BUG#3: all exceptions caught so
            one wallet's failure never crashes the session."""
            override = (wallet_overrides or {}).get(idx, {})
            try:
                live_result = self.mint_executor.mint(
                    chain=chain,
                    contract_address=override.get("contract_address", contract_address),
                    calldata=override.get("calldata", calldata),
                    value=override.get("value", value),
                    wallet_index=idx,
                    gas_limit=override.get("gas_limit", gas_limit),
                    max_attempts=max_attempts_per_wallet,
                    receipt_timeout=receipt_timeout,
                    gas_bump_pct=gas_bump_pct,
                    max_start_wait_attempts=max_start_wait_attempts,
                )
                return {"wallet_index": idx, "dry_run": None, "live": live_result}
            except IndexError as e:
                logger.error(f"Wallet index {idx} out of range: {e}")
                return {"wallet_index": idx, "dry_run": None, "live": {
                    "success": False, "error": {"category": "invalid_wallet_index", "message": str(e)}
                }}
            except Exception as e:
                logger.error(f"Unexpected error minting wallet {idx}: {e}", exc_info=True)
                return {"wallet_index": idx, "dry_run": None, "live": {
                    "success": False, "error": {"category": "unexpected", "message": str(e)}
                }}

        # BUG#2: parallel execution for contested drops
        if parallel and len(wallet_indices) > 1:
            workers = min(max_workers, len(wallet_indices))
            results = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_mint_single, idx): idx for idx in wallet_indices}
                for future in as_completed(futures):
                    results.append(future.result())
            # Sort by wallet_index for consistent output
            results.sort(key=lambda r: r["wallet_index"])
        else:
            results = [_mint_single(idx) for idx in wallet_indices]

        # BUG#20: detailed success/fail counts
        success_count = sum(1 for r in results if r.get("live", {}).get("success"))
        fail_count = len(results) - success_count

        return {
            "session_success": success_count > 0,
            "success_count": success_count,
            "fail_count": fail_count,
            "wallets_processed": len(results),
            "results": results,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=== SeaDropMintSkill Phase 3 Test ===")
    # Test without forcing wallets (good for CI / partial testing)
    skill = SeaDropMintSkill(load_wallets=False)
    print(f"RPC chains configured: {list(skill.rpc_manager.config.rpc_urls.keys())}")
    print("Gas config:", skill.gas_manager.config)
    print("Error metrics:", skill.get_error_metrics())

    # Full init with wallets (will warn if no PRIVATE_KEYS)
    print("\n--- Full init with wallets (optional) ---")
    try:
        skill_full = SeaDropMintSkill(load_wallets=True)
        if skill_full.wallet_manager:
            print(skill_full.wallet_manager.summary())
        else:
            print("No wallets loaded (PRIVATE_KEYS not set or invalid)")
    except Exception as e:
        print(f"Wallet init note: {e}")
