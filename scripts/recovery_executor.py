#!/usr/bin/env python3
"""
RecoveryExecutor v1.0 (Phase 3)
================================
Executes recovery actions suggested by ErrorAnalyzer.
Integrates with RPCManager (switch + mark failure) and WalletManager (nonce refresh).

Designed to be called from MintExecutor in retry loops.
"""

import logging
import time
from typing import Any, Dict, Optional

from .error_analyzer import AnalyzedError, RecoveryAction
from .rpc_manager import RPCManager
from .wallet_manager import WalletManager


class RecoveryExecutor:
    """
    Production-grade recovery handler.
    - Performs side effects for SWITCH_RPC, REFRESH_NONCE, WAIT_*
    - Returns structured result for MintExecutor / agent reasoning
    - Never blocks forever; respects wait_seconds from analyzer
    """

    def __init__(self, rpc_manager: RPCManager, wallet_manager: Optional[WalletManager] = None):
        self.rpc_manager = rpc_manager
        self.wallet_manager = wallet_manager
        self.logger = logging.getLogger(__name__)

    def execute(
        self, analyzed: AnalyzedError, context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Execute the suggested recovery action.
        Returns dict with execution status + useful data for next attempt.
        """
        context = context or {}
        action = analyzed.suggested_action
        result: Dict[str, Any] = {
            "action": action.value,
            "retryable": analyzed.retryable,
            "executed": False,
            "wait_seconds": analyzed.wait_seconds,
            # FIX C2: explicit signal for whether this call actually slept.
            # MintExecutor used to infer it from `wait_seconds != 0`, which is
            # true for several actions this method never sleeps on — so the
            # retry loop skipped its own backoff and spun with no delay at all.
            "slept": False,
            "extra": {},
        }

        try:
            if action == RecoveryAction.SWITCH_RPC:
                chain = context.get("chain", "eth")
                current_url = context.get("rpc_url")
                if current_url:
                    self.rpc_manager.mark_failure(current_url)
                # BUG#21: actively exclude the URL that just failed instead of
                # letting get_web3() potentially hand it straight back.
                exclude = {current_url} if current_url else None
                new_w3 = self.rpc_manager.get_web3(chain, exclude=exclude)
                result["new_web3"] = new_w3
                result["executed"] = True
                self.logger.info(f"Switched RPC for chain={chain}")

            elif action == RecoveryAction.REFRESH_NONCE:
                address = context.get("address")
                w3 = context.get("w3")
                if self.wallet_manager and address and w3:
                    new_nonce = self.wallet_manager.get_nonce(w3, address)
                    result["new_nonce"] = new_nonce
                    result["executed"] = True
                    self.logger.info(f"Refreshed nonce for {address}: {new_nonce}")
                else:
                    result["extra"]["reason"] = "missing wallet_manager or context"

            elif action in (RecoveryAction.RETRY_BACKOFF, RecoveryAction.WAIT_UNTIL_START):
                if analyzed.wait_seconds > 0:
                    self.logger.info(f"Waiting {analyzed.wait_seconds}s for {action.value}")
                    time.sleep(analyzed.wait_seconds)
                    result["slept"] = True
                result["executed"] = True

            elif action in (RecoveryAction.SKIP_WALLET, RecoveryAction.ABORT_WALLET):
                result["skip_wallet"] = True
                result["executed"] = True
                self.logger.warning(f"Action {action.value} — skipping wallet")

            elif action == RecoveryAction.INCREASE_GAS:
                # Caller should increase gas in next tx build
                result["increase_gas"] = True
                result["executed"] = True

            elif action == RecoveryAction.RETRY:
                result["executed"] = True

            else:
                result["extra"]["note"] = "No specific recovery side-effect for this action"

        except Exception as e:
            self.logger.error(f"Recovery execution failed for {action.value}: {e}")
            result["error"] = str(e)

        return result
