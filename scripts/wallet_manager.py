#!/usr/bin/env python3
"""
WalletManager v2.0 — Secure multi-wallet loader (max 5 recommended)
===================================================================
- Loads private keys ONLY from environment (never hardcoded)
- Validates max 5 wallets
- Returns eth_account.Account objects
- Provides current nonce helper
- Strong security warnings + logging (never logs keys)

Used together with GasManager + RPCManager in Phase 3+.
"""

import logging
import os
from dataclasses import dataclass
from typing import List, Optional

from dotenv import load_dotenv
from eth_account import Account
from web3 import Web3

logger = logging.getLogger(__name__)

# BUG#11: removed module-level load_dotenv. It's now called from
# SeaDropMintSkill.__init__ (single point) so .env changes are picked up
# when the skill is instantiated, not frozen at import time.


@dataclass
class WalletConfig:
    max_wallets: int = 5
    require_env: bool = True


class WalletManager:
    """
    Secure wallet loader for small-scale minting (your use case: max 5 wallets).
    """

    def __init__(self, config: Optional[WalletConfig] = None):
        self.config = config or WalletConfig()
        self.logger = logging.getLogger(__name__)
        self._wallets: List[Account] = []
        self._load_wallets()

    def _load_wallets(self):
        """Load from PRIVATE_KEYS env var (comma separated)."""
        keys_str = os.getenv("PRIVATE_KEYS", "")
        if not keys_str:
            if self.config.require_env:
                raise ValueError(
                    "PRIVATE_KEYS not found in environment. "
                    "Set it in .env (comma separated, max 5 keys)."
                )
            return

        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        if len(keys) > self.config.max_wallets:
            self.logger.warning(
                f"More than {self.config.max_wallets} keys provided. "
                f"Only first {self.config.max_wallets} will be used."
            )
            keys = keys[: self.config.max_wallets]

        self._wallets = []
        seen_addresses: set = set()
        for key in keys:
            try:
                account = Account.from_key(key)
                addr_lower = account.address.lower()
                if addr_lower in seen_addresses:
                    self.logger.warning(
                        f"Duplicate wallet skipped: {account.address} "
                        f"(same key or collision already loaded)"
                    )
                    continue
                seen_addresses.add(addr_lower)
                self._wallets.append(account)
                # Never log the actual key
                self.logger.info(f"Loaded wallet: {account.address}")
            except Exception as e:
                self.logger.error(f"Failed to load wallet key: {e}")

        if not self._wallets:
            raise ValueError("No valid wallets loaded from PRIVATE_KEYS")

    @property
    def wallets(self) -> List[Account]:
        return self._wallets.copy()  # return copy for safety

    @property
    def addresses(self) -> List[str]:
        return [w.address for w in self._wallets]

    def get_account(self, index: int = 0) -> Account:
        # A negative index used to pass this check and silently return a
        # DIFFERENT wallet via Python's wrap-around indexing — i.e. mint from
        # a wallet the caller never asked for. Rejected explicitly now.
        if index < 0 or index >= len(self._wallets):
            raise IndexError(f"Wallet index {index} out of range (have {len(self._wallets)})")
        return self._wallets[index]

    def get_nonce(self, w3: Web3, address: str) -> int:
        """Get current pending nonce (important for mint bots).

        BUG#12: if the pending nonce call fails, the fallback to latest
        uses the SAME RPC — which will also fail if the RPC is down.
        Re-raise the original error so the caller can switch RPCs."""
        try:
            return w3.eth.get_transaction_count(address, "pending")
        except Exception as e:
            self.logger.error(f"Failed to get pending nonce for {address}: {e}")
            try:
                return w3.eth.get_transaction_count(address)
            except Exception as e2:
                self.logger.error(f"Nonce fallback also failed for {address}: {e2}")
                raise  # Let caller handle (switch RPC / retry)

    def get_wallet_count(self) -> int:
        return len(self._wallets)

    def summary(self) -> str:
        return f"Loaded {len(self._wallets)} wallet(s) — addresses: {self.addresses}"
