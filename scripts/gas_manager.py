#!/usr/bin/env python3
"""
GasManager v2.1 (Phase 2 Polish) — Production-ready gas & fee management
========================================================================
Supports:
- EIP-1559 (maxFeePerGas + maxPriorityFeePerGas) for L2s & modern chains
- Legacy gasPrice fallback
- Dynamic buffer on gas limit + safety cap
- from_env() loader for GAS_* settings
- Clean composition (no inheritance)

Used by MintExecutor in later phases.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from web3 import Web3
from web3.types import TxParams
from web3.exceptions import ContractLogicError

logger = logging.getLogger(__name__)


@dataclass
class GasConfig:
    gas_limit_buffer: float = 1.25          # 25% extra buffer
    max_gas_price_gwei: int = 120           # Safety cap (ETH mainnet)
    priority_fee_gwei: int = 2              # Default for EIP-1559
    fallback_gas_price_gwei: int = 30
    default_gas_limit: int = 500_000        # BUG#6: raised from 300k + configurable


class GasManager:
    """
    Handles all gas-related calculations.
    Composable — pass your own GasConfig.
    """

    def __init__(self, config: Optional[GasConfig] = None):
        self.config = config or GasConfig()
        self.logger = logging.getLogger(__name__)

    def get_current_gas_price(self, w3: Web3, use_eip1559: bool = True) -> Dict[str, int]:
        """
        Returns gas price info in wei.
        For EIP-1559 chains: returns maxFeePerGas + maxPriorityFeePerGas
        For legacy: returns gasPrice
        """
        try:
            if use_eip1559:
                # Try EIP-1559
                base_fee = w3.eth.get_block("latest").get("baseFeePerGas")
                if base_fee is None:
                    # Node/chain didn't report a base fee (non-EIP-1559 chain or odd RPC
                    # response). Previously this silently defaulted to 0, which produced
                    # a max_fee far below real network conditions (tx stuck/underpriced).
                    # Fail closed to legacy pricing instead of guessing.
                    self.logger.warning(
                        "baseFeePerGas missing from latest block; falling back to legacy gas pricing"
                    )
                    return self._legacy_gas_price(w3)

                priority = w3.to_wei(self.config.priority_fee_gwei, "gwei")

                # base_fee can rise up to 12.5%/block under sustained congestion —
                # exactly what a contested mint looks like. Buffering only the
                # priority fee (previously: base_fee + priority*2) leaves maxFeePerGas
                # too low after ~2 congested blocks and the tx gets stuck. Scale the
                # base fee itself instead, for headroom across several blocks.
                max_fee = (base_fee * 2) + priority

                # Apply safety cap
                max_fee_gwei = w3.from_wei(max_fee, "gwei")
                if max_fee_gwei > self.config.max_gas_price_gwei:
                    max_fee = w3.to_wei(self.config.max_gas_price_gwei, "gwei")
                    self.logger.warning(f"Gas price capped at {self.config.max_gas_price_gwei} gwei")

                # maxPriorityFeePerGas must never exceed maxFeePerGas or the node
                # rejects the tx outright. Capping max_fee above without re-checking
                # priority could otherwise leave priority > max_fee (e.g. a high
                # PRIORITY_FEE_GWEI combined with a low MAX_GAS_PRICE_GWEI).
                if priority > max_fee:
                    self.logger.warning(
                        f"Priority fee ({w3.from_wei(priority, 'gwei')} gwei) exceeded "
                        f"capped max fee ({w3.from_wei(max_fee, 'gwei')} gwei); clamping priority"
                    )
                    priority = max_fee

                return {
                    "maxFeePerGas": max_fee,
                    "maxPriorityFeePerGas": priority,
                    "type": 2,
                }
            else:
                return self._legacy_gas_price(w3)

        except Exception as e:
            self.logger.error(f"Failed to get gas price: {e}")
            # Safe fallback
            self.logger.warning(f"Using configurable fallback gas price: {self.config.fallback_gas_price_gwei} gwei")
            return {"gasPrice": w3.to_wei(self.config.fallback_gas_price_gwei, "gwei")}

    def _legacy_gas_price(self, w3: Web3) -> Dict[str, int]:
        """Legacy gasPrice with the same safety cap applied.

        FIX B: deliberately does NOT set "type": 0. Any tx dict containing a
        "type" key gets routed to eth_account's TypedTransaction.from_dict,
        which only knows types 1/2/3/4 and raises
        `TypeError: Unknown Transaction type: 0` for a legacy tx. That TypeError
        was then swallowed by MintExecutor's broad `except Exception`, surfaced
        as a useless UNKNOWN error, and retried until max_attempts — so every
        mint on a non-EIP-1559 chain (or any time baseFeePerGas was briefly
        missing from the RPC response) failed for a reason nothing reported.
        A legacy tx is signalled by the ABSENCE of "type" plus a "gasPrice".
        """
        gas_price = w3.eth.gas_price
        gas_price_gwei = w3.from_wei(gas_price, "gwei")
        if gas_price_gwei > self.config.max_gas_price_gwei:
            gas_price = w3.to_wei(self.config.max_gas_price_gwei, "gwei")
            self.logger.warning(f"Gas price capped at {self.config.max_gas_price_gwei} gwei")
        return {"gasPrice": gas_price}

    def estimate_gas_with_buffer(
        self, w3: Web3, tx: TxParams, buffer: Optional[float] = None
    ) -> int:
        """
        Estimate gas and apply buffer.
        """
        buffer = buffer or self.config.gas_limit_buffer
        try:
            estimated = w3.eth.estimate_gas(tx)
            buffered = int(estimated * buffer)
            self.logger.debug(f"Gas estimated: {estimated} → buffered: {buffered}")
            return buffered
        except ContractLogicError:
            # Simulation reverted: this tx WILL fail on-chain (sold out, not started,
            # bad merkle proof, etc). Don't mask it with a fake gas limit and let it
            # get broadcast anyway — that just burns real gas for a guaranteed failure.
            # Let the caller catch this and route it through ErrorAnalyzer.
            self.logger.error("Gas estimation reverted — tx would fail on-chain, not using fallback gas limit")
            raise
        except Exception as e:
            self.logger.warning(f"Gas estimation failed (RPC-level): {e}. Using default {self.config.default_gas_limit}")
            return self.config.default_gas_limit

    @classmethod
    def from_env(cls) -> "GasManager":
        """
        Create GasManager from environment variables (matches .env.example).
        Falls back to safe defaults if env vars missing or invalid.
        """
        # BUG#28: DEFAULT_GAS_LIMIT used to be parsed after this try/except,
        # so a malformed value crashed from_env() outright instead of
        # falling back like every other GAS_* var. Parsed together now.
        try:
            buffer = float(os.getenv("GAS_LIMIT_BUFFER", "1.25"))
            max_gas = int(os.getenv("MAX_GAS_PRICE_GWEI", "120"))
            priority = int(os.getenv("PRIORITY_FEE_GWEI", "2"))
            fallback_gas = int(os.getenv("FALLBACK_GAS_PRICE_GWEI", "30"))
            default_gl = int(os.getenv("DEFAULT_GAS_LIMIT", "500000"))
        except (ValueError, TypeError):
            logger.warning("Invalid GAS_* env values, using defaults")
            buffer, max_gas, priority, fallback_gas, default_gl = 1.25, 120, 2, 30, 500_000

        config = GasConfig(
            gas_limit_buffer=buffer,
            max_gas_price_gwei=max_gas,
            priority_fee_gwei=priority,
            fallback_gas_price_gwei=fallback_gas,
            default_gas_limit=default_gl,
        )
        return cls(config)
